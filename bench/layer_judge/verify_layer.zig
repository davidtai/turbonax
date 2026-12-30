// SPDX-License-Identifier: Apache-2.0
//! Whole served linear-verify (`M in {2, 4, 8}`) HINT GDN+MoE layer judge (`base` vs `copy` vs `cand`)
//! supporting all 4 served HINT packs (`hint8`, `hint6`, `hint5`, `hint4`), exact AGX code-size
//! reporting, automated `ReplayGraph` launch/grid/TG/wait verification, 0-ULP 6-layer cold-DRAM
//! parity, and `PairedGate` layer + solo timing (`<= +0.25%` verify regression gate).

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const base_hc = @import("base_hc");
const base_gdn = @import("base_gdn");
const base_quant = @import("base_quant");
const base_nax = @import("base_nax_int8");
const cand_hc = @import("cand_hc");
const cand_gdn = @import("cand_gdn");
const cand_quant = @import("cand_quant");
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
    attn_rot: qs.Pipeline = undefined,
    gdn_in: qs.Pipeline = undefined,
    gdn_step: qs.Pipeline = undefined,
    gdn_ng: qs.Pipeline = undefined,
    gdn_out: qs.Pipeline = undefined,
    router: qs.Pipeline = undefined,
    moe_s1: qs.Pipeline = undefined,
    moe_mid: qs.Pipeline = undefined,
    moe_s2: qs.Pipeline = undefined,
};

fn TreeApi(comptime hc: type, comptime gdn: type, comptime quant: type, comptime nax: type) type {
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

        fn hcL2Bundle(pack: PackId, m: u32) qs.KernelBundle {
            const idx = hc.hc_unified.findL2Row(hcQuant(pack), true, m) orelse @panic("missing L2_TABLE row");
            return hc.hc_unified.L2_TABLE[idx].bundle;
        }

        fn gemvBundle(pack: PackId, m: u32) qs.KernelBundle {
            var buf: [64]u8 = undefined;
            const name = switch (pack) {
                .hint8, .hint8e5, .hint8e6 => std.fmt.bufPrint(&buf, "qs_fus__nax_int8_gemv_i8_b256f_m{d}_bf16", .{m}) catch unreachable,
                .hint6 => std.fmt.bufPrint(&buf, "qs_fus__nax_int8_gemv_hint6v2_b256f_m{d}_bf16", .{m}) catch unreachable,
                .hint5 => std.fmt.bufPrint(&buf, "qs_fus__nax_int8_gemv_hint5v2_b256f_m{d}_bf16", .{m}) catch unreachable,
                .hint4 => std.fmt.bufPrint(&buf, "qs_fus__nax_int8_gemv_hint4v2_b256f_m{d}_bf16", .{m}) catch unreachable,
            };
            return if (pack.isHint8Trunk())
                pc.findBundleByFn(nax.dispatch.allServedBundles(), name)
            else
                pc.findBundleByFn(nax.dispatch.allServedHintGemvBundles(), name);
        }

        fn gdnStepBundle(m: u32) !qs.KernelBundle {
            return gdn.gdn_unified.stepVerLinBundle(m);
        }

        fn gdnNgBundle() qs.KernelBundle {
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

        fn moeS2Bundle(pack: PackId) qs.KernelBundle {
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

        fn fcHcL1(pack: PackId, m: u32) !qs.FnConstants {
            return hc.hc_unified.buildL1FnConstants(hcQuant(pack), m);
        }

        fn fcHcL2(pack: PackId, m: u32) !qs.FnConstants {
            return hc.hc_unified.buildL2FnConstants(hcQuant(pack), m);
        }

        fn l1GridTg(pack: PackId, m: u32) struct { grid: [3]u32, tg: [3]u32 } {
            const sched = hc.hc_unified.l1Schedule(hcQuant(pack), true, m);
            return .{ .grid = sched.grid, .tg = sched.tg };
        }

        fn fcGemv(pack: PackId, n_dim: u32, k_dim: u32) !qs.FnConstants {
            return if (pack.isHint8Trunk())
                nax.buildGemvFnConstants(n_dim, k_dim)
            else
                nax.buildHintGemvFnConstants(n_dim, k_dim);
        }

        fn fcGdnNg() !qs.FnConstants {
            return gdn.buildNormGateUnifiedRotFnConstants(.{
                .hv = pc.GDN_HV,
                .z_off = pc.GDN_QKV,
                .z_stride = pc.HINT_GDN_N,
                .eps_bits = @bitCast(@as(f32, 1e-6)),
            });
        }

        fn fcMoeS1(m: u32) !qs.FnConstants {
            const g = nax.moe_unified_graphs;
            var fc: qs.FnConstants = .none;
            try fc.putUint32(g.FC_S1_K, pc.HIDDEN);
            try fc.putUint32(g.FC_S1_INTER, pc.INTER);
            try fc.putUint32(g.FC_S1_NS, pc.NS);
            try fc.putUint32(g.FC_S1_E, pc.E_DIM);
            try fc.putUint32(g.FC_S1_M, m);
            try fc.putUint32(g.FC_S1_H4_COLS, g.S1_HINT4V2_S16D16_VERIFY_N_TILE);
            return fc;
        }

        fn fcMoeMid() !qs.FnConstants {
            const g = nax.moe_unified_graphs;
            var fc: qs.FnConstants = .none;
            try fc.putUint32(g.FC_MID_INTER, pc.INTER);
            try fc.putUint32(g.FC_MID_NS, pc.NS);
            return fc;
        }

        fn fcMoeS2(m: u32) !qs.FnConstants {
            const g = nax.moe_unified_graphs;
            var fc: qs.FnConstants = .none;
            try fc.putUint32(g.FC_S2_H, pc.HIDDEN);
            try fc.putUint32(g.FC_S2_INTER, pc.INTER);
            try fc.putUint32(g.FC_S2_NS, pc.NS);
            try fc.putUint32(g.FC_S2_E, pc.E_DIM);
            try fc.putUint32(g.FC_S2_M, m);
            return fc;
        }

        fn captureHint8RotBundle(allocator: std.mem.Allocator, x: qs.Tensor, x_rot: qs.Tensor) !qs.KernelBundle {
            const Cap = struct {
                var captured: ?qs.KernelBundle = null;
                fn compile(_: *anyopaque, _: qs.KernelLanguage, src: []const u8, name: [:0]const u8, mode: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
                    captured = .{ .fn_name_z = name, .msl_source = src, .math_mode = mode };
                    return .{
                        .raw = @ptrFromInt(0x100000),
                        .max_threads_per_block = 1024,
                        .warp_size = 32,
                        .static_tg_memory_bytes = 0,
                        .written_slots = null,
                    };
                }
                fn setKernel(_: *anyopaque, _: *anyopaque) void {}
                fn barrier(_: *anyopaque) void {}
                fn launch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
            };
            Cap.captured = null;
            var vt = qs.backend.stubVTable(.metal);
            vt.kernelCompile = Cap.compile;
            qs.backend.setTestEncoderHooksForTest(&vt, .{
                .encSetKernel = Cap.setKernel,
                .encBarrier = Cap.barrier,
                .encLaunchBlocks = Cap.launch,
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
            try enc.attachRecorder(&rg);
            _ = try quant.encodeHint8Rot(dev, &cache, &enc, .{ .x = x, .x_rot = x_rot });
            try enc.attachRecorder(null);
            return Cap.captured orelse error.BundleCaptureFailed;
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

        fn encodeGemvWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, x: qs.Tensor, w_q: qs.Tensor, w_ms: ?qs.Tensor, w_s: qs.Tensor, y_out: qs.Tensor) !void {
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
                const grid: [3]u32 = .{ (v.dims.n + d.GEMV_BN - 1) / d.GEMV_BN, 1, 1 };
                const tg: [3]u32 = .{ d.SIMD_WIDTH, d.GEMV_NSG, 1 };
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
                const grid: [3]u32 = .{ (v.dims.n + d.GEMV_BN - 1) / d.GEMV_BN, 1, 1 };
                const tg: [3]u32 = .{ d.SIMD_WIDTH, d.GEMV_NSG, 1 };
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

        fn encodeGdnStepVerLinWithPso(enc: *qs.Encoder, pso: qs.Pipeline, lw: *const LayerWeights, qkvz: qs.Tensor, mixed: qs.Tensor, q_scale: qs.Tensor, k_scale: qs.Tensor, gdn_y: qs.Tensor, pk: qs.Tensor, pv: qs.Tensor, pg: qs.Tensor, conv_replay: qs.Tensor) !void {
            _ = try gdn.gdn_unified.encodeStepSplit4VerifyLinearWithPso(enc, pso, .{
                .qkv = qkvz,
                .x_in = mixed,
                .w_ab = lw.w_ab,
                .conv_state = lw.conv_in,
                .state_in = lw.state_in,
                .conv_w = lw.conv_w,
                .a_log = lw.a_log,
                .dt_bias = lw.dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .y_out = gdn_y,
                .pk = pk,
                .pv = pv,
                .pg = pg,
                .conv_in = conv_replay,
                .conv_out = lw.conv_out,
                .state_out = lw.state_out,
            });
        }

        fn encodeGdnNgWithPso(enc: *qs.Encoder, pso: qs.Pipeline, lw: *const LayerWeights, gdn_y: qs.Tensor, qkvz: qs.Tensor, y_rot: qs.Tensor) !void {
            _ = try gdn.encodeNormGateUnifiedRotWithPso(enc, pso, true, .{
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
            "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint5v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint6v2_s16d16_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint4v2_s16d16_sh_hint6v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint3v2_s16d16_sh_hint5v2_bf16",
            "qs_fus__nax_int8_moe_unified_decode_s2_hint2v2_g8m5_sh_hint4v2_bf16",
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

        fn encodeMoeS1WithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, m: u32, lw: *const LayerWeights, bank: *const MoeBank, x_rot: qs.Tensor, r_logits: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sw_f32: qs.Tensor) !void {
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
            const n_tile = g.S1_HINT4V2_S16D16_VERIFY_N_TILE;
            const max_n = @max(pc.INTER, pc.NS);
            try enc.launchThreadgroups(ticket, .{ m, (max_n + n_tile - 1) / n_tile, pc.TOPK + 1 }, .{ 32, n_tile, 1 });
        }

        fn encodeMoeMidWithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, m: u32, sw_f32: qs.Tensor, act_out: qs.Tensor) !void {
            const g = nax.moe_unified_graphs;
            const root = g.graph_mid_fwht256.single;
            const ticket = try moeTicket(act_out);
            const vp: g.MoeUnifiedMidFwhtParams = .{ .m_rows = m };
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            try enc.setTensorReadOnly(sw_f32, comptime nax.dispatch.bufSlot(root, "sw_in"));
            try enc.setTensor(act_out, comptime nax.dispatch.bufSlot(root, "act_out"));
            try enc.setValue(g.MoeUnifiedMidFwhtParams, &vp, comptime nax.dispatch.paramsSlot(root));
            const max_n = @max(pc.INTER, pc.NS);
            try enc.launchThreadgroups(ticket, .{ (max_n + g.MID_FWHT_N_TILE - 1) / g.MID_FWHT_N_TILE, m * (pc.TOPK + 1), 1 }, .{ g.MID_FWHT_TG, 1, 1 });
        }

        fn encodeMoeS2WithPso(enc: *qs.Encoder, pso: qs.Pipeline, fc: *const qs.FnConstants, pack: PackId, m: u32, lw: *const LayerWeights, bank: *const MoeBank, act_out: qs.Tensor, inds: qs.Tensor, scores: qs.Tensor, sg_logit: qs.Tensor, br_out: qs.Tensor) !void {
            const g = nax.moe_unified_graphs;
            const ticket = try moeTicket(br_out);
            try enc.bindSpecializedPipeline(ticket, pso, fc);
            if (pack.isHint8Trunk()) {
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
                try enc.setTensorReadOnly(act_out, comptime nax.dispatch.bufSlot(root, "act_in"));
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
            try enc.launchThreadgroups(ticket, .{ m, (pc.HIDDEN + g.S2_HINT4L_DECODE_COLS_PER_TG - 1) / g.S2_HINT4L_DECODE_COLS_PER_TG, 1 }, .{ 32, g.S2_HINT4L_DECODE_TG / 32, 1 });
        }
    };
}

const BaseApi = TreeApi(base_hc, base_gdn, base_quant, base_nax);
const CandApi = TreeApi(cand_hc, cand_gdn, cand_quant, cand_nax);

fn tagCopyMsl(allocator: std.mem.Allocator, src: []const u8, tag: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}\nstruct _judge_ver_copy_{s} {{}};\n", .{ src, tag });
}

fn copyBundleAlloc(allocator: std.mem.Allocator, base: qs.KernelBundle, tag: []const u8) !qs.KernelBundle {
    const src = base.msl_source orelse return error.UnsupportedOperation;
    return .{
        .fn_name_z = base.fn_name_z,
        .msl_source = try tagCopyMsl(allocator, src, tag),
        .math_mode = base.math_mode,
    };
}

fn fcEqual(a: qs.FnConstants, b: qs.FnConstants) bool {
    return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

const Bench = struct {
    allocator: std.mem.Allocator,
    cfg: JudgeConfig,
    replaced: RoleSet,
    base_rot_bundle: qs.KernelBundle,
    cand_rot_bundle: qs.KernelBundle,

    ctx: *qs.Context,
    arena: *qs.Arena,
    pc_shared: *qs.PipelineCache,
    pc_base: *qs.PipelineCache,
    pc_copy: *qs.PipelineCache,
    pc_cand: *qs.PipelineCache,
    owned_msls: std.ArrayList([]u8) = .empty,

    layers: [pc.N_VERIFY_LAYERS]LayerWeights = undefined,
    moe_banks: [pc.N_MOE_BANKS]MoeBank = undefined,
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
    qkvz: qs.Tensor = undefined,
    gdn_y: qs.Tensor = undefined,
    pk: qs.Tensor = undefined,
    pv: qs.Tensor = undefined,
    pg: qs.Tensor = undefined,
    conv_replay: qs.Tensor = undefined,
    y_rot: qs.Tensor = undefined,
    r_logits: qs.Tensor = undefined,
    sg_logit: qs.Tensor = undefined,
    inds: qs.Tensor = undefined,
    scores: qs.Tensor = undefined,
    sw_f32: qs.Tensor = undefined,
    act_out: qs.Tensor = undefined,

    fc_gdn_in: qs.FnConstants = undefined,
    fc_gdn_out: qs.FnConstants = undefined,
    fc_gdn_ng: qs.FnConstants = undefined,
    fc_moe_s1: qs.FnConstants = undefined,
    fc_moe_mid: qs.FnConstants = undefined,
    fc_moe_s2: qs.FnConstants = undefined,

    shared_psos: ArmPsos = .{},
    base_psos: ArmPsos = .{},
    copy_psos: ArmPsos = .{},
    cand_psos: ArmPsos = .{},

    fn detectReplacedRoles(cfg: JudgeConfig, base_rot: qs.KernelBundle, cand_rot: qs.KernelBundle) !RoleSet {
        var set: RoleSet = .{};
        const m = cfg.verify_m;
        if (cfg.roles_override) |ov| {
            set = ov;
        } else {
            const b_l1_fc = try BaseApi.fcHcL1(cfg.pack, m);
            const c_l1_fc = try CandApi.fcHcL1(cfg.pack, m);
            if (!pc.bundlesEqual(BaseApi.hcL1Bundle(cfg.pack), CandApi.hcL1Bundle(cfg.pack)) or !fcEqual(b_l1_fc, c_l1_fc)) set.add(.hc_l1);
            const b_l2_fc = try BaseApi.fcHcL2(cfg.pack, m);
            const c_l2_fc = try CandApi.fcHcL2(cfg.pack, m);
            if (!pc.bundlesEqual(BaseApi.hcL2Bundle(cfg.pack, m), CandApi.hcL2Bundle(cfg.pack, m)) or !fcEqual(b_l2_fc, c_l2_fc)) set.add(.hc_l2);
            if (!pc.bundlesEqual(base_rot, cand_rot)) set.add(.attn_rot);
            if (!pc.bundlesEqual(BaseApi.gemvBundle(cfg.pack, m), CandApi.gemvBundle(cfg.pack, m))) {
                set.add(.gdn_in);
                set.add(.gdn_out);
            }
            if (!pc.bundlesEqual(try BaseApi.gdnStepBundle(m), try CandApi.gdnStepBundle(m))) set.add(.gdn_step);
            if (!pc.bundlesEqual(BaseApi.gdnNgBundle(), CandApi.gdnNgBundle())) set.add(.gdn_ng);
            if (!pc.bundlesEqual(BaseApi.routerBundle(), CandApi.routerBundle())) set.add(.router);
            if (!pc.bundlesEqual(BaseApi.moeS1Bundle(cfg.pack), CandApi.moeS1Bundle(cfg.pack))) set.add(.moe_s1);
            if (!pc.bundlesEqual(BaseApi.moeMidBundle(), CandApi.moeMidBundle())) set.add(.moe_mid);
            if (!pc.bundlesEqual(BaseApi.moeS2Bundle(cfg.pack), CandApi.moeS2Bundle(cfg.pack))) set.add(.moe_s2);
        }

        // `gdn_in` and `gdn_out` share one M-row GEMV MSL text on all 4 packs in verify mode.
        if (set.has(.gdn_in) or set.has(.gdn_out)) {
            set.add(.gdn_in);
            set.add(.gdn_out);
        }

        if (set.count() == 0) {
            if (!cfg.allow_identical) {
                std.debug.print(
                    "[LAYER-JUDGE] ERROR: 0 roles differ between base and cand for mode=verify m={d} pack={s}.\n",
                    .{ m, cfg.pack.name() },
                );
                return error.NoChangedRolesInPack;
            }
            set.add(.hc_l1);
        }
        return set;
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
            return .{ .norm_w = norm_w, .down_w = down_w, .down_ms = down_ms, .down_s = down_s, .inj_w = inj_w, .up_w = up_w, .up_ms = up_ms, .up_s = up_s };
        }
        const down_w = try p.arena.allocTensor(&.{ pc.N_DOWN, pc.KH }, .int8);
        const down_s = try p.arena.allocTensor(&.{ pc.KH / 256, pc.N_DOWN }, .float32);
        const up_w = try p.arena.allocTensor(&.{ pc.HIDDEN, pc.HC, pc.N_DOWN }, .int8);
        const up_s = try p.arena.allocTensor(&.{ pc.HIDDEN, pc.HC }, .float32);
        pc.fillI8Fast(down_w.hostSlice(i8).?, sl + 2);
        pc.fillF32Range(down_s.hostSlice(f32).?, sl + 3, 0.0005, 0.002);
        pc.fillI8Fast(up_w.hostSlice(i8).?, sl + 5);
        pc.fillF32Range(up_s.hostSlice(f32).?, sl + 6, 0.0005, 0.002);
        return .{ .norm_w = norm_w, .down_w = down_w, .down_ms = null, .down_s = down_s, .inj_w = inj_w, .up_w = up_w, .up_ms = null, .up_s = up_s };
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
        const m = p.cfg.verify_m;
        const m_i: i32 = @intCast(m);
        p.fc_gdn_in = try BaseApi.fcGemv(p.cfg.pack, pc.HINT_GDN_N, pc.HIDDEN);
        p.fc_gdn_out = try BaseApi.fcGemv(p.cfg.pack, pc.HIDDEN, pc.GDN_Z);
        p.fc_gdn_ng = try BaseApi.fcGdnNg();
        p.fc_moe_s1 = try BaseApi.fcMoeS1(m);
        p.fc_moe_mid = try BaseApi.fcMoeMid();
        p.fc_moe_s2 = try BaseApi.fcMoeS2(m);

        p.gdn_q_scale = try p.arena.allocTensor(&.{1}, .bfloat16);
        p.gdn_k_scale = try p.arena.allocTensor(&.{1}, .bfloat16);
        p.gdn_q_scale.hostSlice(u16).?[0] = pc.f32ToBf16(0.08838835);
        p.gdn_k_scale.hostSlice(u16).?[0] = pc.f32ToBf16(0.08838835);

        p.h_init = try p.arena.allocTensor(&.{ m_i, pc.HC, pc.HIDDEN }, .bfloat16);
        p.br_init = try p.arena.allocTensor(&.{ m_i, pc.HIDDEN }, .bfloat16);
        p.inj_init = try p.arena.allocTensor(&.{ m_i, pc.HC }, .bfloat16);
        pc.fillBf16Range(p.h_init.hostSlice(u16).?, 0xA100_0001 + m, 0.35);
        pc.fillBf16Range(p.br_init.hostSlice(u16).?, 0xA100_0002 + m, 0.20);
        pc.fillBf16Pos(p.inj_init.hostSlice(u16).?, 0xA100_0003 + m, 0.05, 0.35);

        for (0..pc.N_MOE_BANKS) |bi| {
            p.moe_banks[bi] = try p.allocMoeBank(0xB200_0000 +% @as(u64, bi) * 0x10_0000);
        }

        const trunk_fmt = BaseApi.trunkHintFmt(p.cfg.pack);
        for (0..pc.N_VERIFY_LAYERS) |li| {
            const sl: u64 = 0x300000 +% @as(u64, li) * 0x1000;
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

        const act_total: i32 = @intCast(m * pc.ACT_ELEMS);
        const pairs_total: i32 = @intCast(m * pc.TOPK);
        p.h_a = try p.arena.allocTensor(&.{ m_i, pc.HC, pc.HIDDEN }, .bfloat16);
        p.h_b = try p.arena.allocTensor(&.{ m_i, pc.HC, pc.HIDDEN }, .bfloat16);
        p.br_out = try p.arena.allocTensor(&.{ m_i, pc.HIDDEN }, .bfloat16);
        p.inj_a = try p.arena.allocTensor(&.{ m_i, pc.HC }, .bfloat16);
        p.inj_b = try p.arena.allocTensor(&.{ m_i, pc.HC }, .bfloat16);
        p.n4 = try p.arena.allocTensor(&.{ 1, m_i, pc.HC, pc.HIDDEN }, .bfloat16);
        p.down_part = try p.arena.allocTensor(&.{ m_i, pc.HC, pc.N_DOWN }, .float32);
        p.inj_part = try p.arena.allocTensor(&.{ m_i, pc.HC, pc.HC }, .float32);
        p.mixed = try p.arena.allocTensor(&.{ m_i, pc.HIDDEN }, .bfloat16);
        p.x_rot = try p.arena.allocTensor(&.{ m_i, pc.HIDDEN }, .bfloat16);
        p.qkvz = try p.arena.allocTensor(&.{ m_i, pc.HINT_GDN_N }, .bfloat16);
        p.gdn_y = try p.arena.allocTensor(&.{ 1, m_i, pc.GDN_HV, pc.GDN_KD }, .bfloat16);
        p.pk = try p.arena.allocTensor(&.{ m_i, pc.GDN_HK, pc.GDN_KD }, .float32);
        p.pv = try p.arena.allocTensor(&.{ m_i, pc.GDN_HV, pc.GDN_KD }, .float32);
        p.pg = try p.arena.allocTensor(&.{ m_i, pc.GDN_HV, 2 }, .float32);
        p.conv_replay = try p.arena.allocTensor(&.{ 3 + m_i, pc.GDN_QKV }, .bfloat16);
        p.y_rot = try p.arena.allocTensor(&.{ m_i, pc.GDN_Z }, .bfloat16);
        p.r_logits = try p.arena.allocTensor(&.{ m_i, pc.E_DIM }, .bfloat16);
        p.sg_logit = try p.arena.allocTensor(&.{m_i}, .bfloat16);
        p.inds = try p.arena.allocTensor(&.{pairs_total}, .uint32);
        p.scores = try p.arena.allocTensor(&.{pairs_total}, .bfloat16);
        p.sw_f32 = try p.arena.allocTensor(&.{act_total}, .float32);
        p.act_out = try p.arena.allocTensor(&.{act_total}, .bfloat16);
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
        const m = p.cfg.verify_m;

        switch (r) {
            .hc_l1 => {
                const fc = if (is_cand) try CandApi.fcHcL1(pack, m) else try BaseApi.fcHcL1(pack, m);
                const base_b = BaseApi.hcL1Bundle(pack);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_hc_l1") else if (is_cand) blk: {
                    const cb = CandApi.hcL1Bundle(pack);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_hc_l1") else cb;
                } else base_b;
                out.hc_l1 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .hc_l2 => {
                const fc = if (is_cand) try CandApi.fcHcL2(pack, m) else try BaseApi.fcHcL2(pack, m);
                const base_b = BaseApi.hcL2Bundle(pack, m);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_hc_l2") else if (is_cand) blk: {
                    const cb = CandApi.hcL2Bundle(pack, m);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_hc_l2") else cb;
                } else base_b;
                out.hc_l2 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .attn_rot => {
                const base_b = p.base_rot_bundle;
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_rot") else if (is_cand) blk: {
                    const cb = p.cand_rot_bundle;
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_rot") else cb;
                } else base_b;
                out.attn_rot = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
            },
            .gdn_in => {
                const fc_in = if (is_cand) try CandApi.fcGemv(pack, pc.HINT_GDN_N, pc.HIDDEN) else p.fc_gdn_in;
                const fc_out = if (is_cand) try CandApi.fcGemv(pack, pc.HIDDEN, pc.GDN_Z) else p.fc_gdn_out;
                const base_b = BaseApi.gemvBundle(pack, m);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gemv_m") else if (is_cand) blk: {
                    const cb = CandApi.gemvBundle(pack, m);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gemv_m") else cb;
                } else base_b;
                out.gdn_in = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc_in);
                out.gdn_out = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc_out);
            },
            .gdn_out => return, // compiled alongside `gdn_in` from shared M-row GEMV MSL
            .gdn_step => {
                const base_b = try BaseApi.gdnStepBundle(m);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_step") else if (is_cand) blk: {
                    const cb = try CandApi.gdnStepBundle(m);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_step") else cb;
                } else base_b;
                out.gdn_step = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, null);
            },
            .gdn_ng => {
                const fc = if (is_cand) try CandApi.fcGdnNg() else p.fc_gdn_ng;
                const base_b = BaseApi.gdnNgBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_gdn_ng") else if (is_cand) blk: {
                    const cb = CandApi.gdnNgBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_gdn_ng") else cb;
                } else base_b;
                out.gdn_ng = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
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
                const fc = if (is_cand) try CandApi.fcMoeS1(m) else p.fc_moe_s1;
                const base_b = BaseApi.moeS1Bundle(pack);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_moe_s1") else if (is_cand) blk: {
                    const cb = CandApi.moeS1Bundle(pack);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_moe_s1") else cb;
                } else base_b;
                out.moe_s1 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .moe_mid => {
                const fc = if (is_cand) try CandApi.fcMoeMid() else p.fc_moe_mid;
                const base_b = BaseApi.moeMidBundle();
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_moe_mid") else if (is_cand) blk: {
                    const cb = CandApi.moeMidBundle();
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_moe_mid") else cb;
                } else base_b;
                out.moe_mid = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            .moe_s2 => {
                const fc = if (is_cand) try CandApi.fcMoeS2(m) else p.fc_moe_s2;
                const base_b = BaseApi.moeS2Bundle(pack);
                const b = if (is_copy) try p.makeTaggedBundle(base_b, "copy_moe_s2") else if (is_cand) blk: {
                    const cb = CandApi.moeS2Bundle(pack);
                    break :blk if (pc.bundlesEqual(base_b, cb)) try p.makeTaggedBundle(cb, "cand_moe_s2") else cb;
                } else base_b;
                out.moe_s2 = try pc.compileBundleStaticFc(p.ctx.dev, cache, b, &fc);
            },
            else => unreachable,
        }
    }

    fn prewarmShared(p: *Bench) !void {
        for (Role.VERIFY_ALL) |r| {
            if (!p.replaced.has(r)) {
                try p.compileRole(p.pc_shared, .base, r, &p.shared_psos);
            }
        }
        p.base_psos = p.shared_psos;
        p.copy_psos = p.shared_psos;
        p.cand_psos = p.shared_psos;
    }

    fn makeBase(p: *Bench) !void {
        for (Role.VERIFY_ALL) |r| {
            if (p.replaced.has(r)) try p.compileRole(p.pc_base, .base, r, &p.base_psos);
        }
    }

    fn makeCopy(p: *Bench) !void {
        for (Role.VERIFY_ALL) |r| {
            if (p.replaced.has(r)) try p.compileRole(p.pc_copy, .copy, r, &p.copy_psos);
        }
    }

    fn makeCand(p: *Bench) !void {
        for (Role.VERIFY_ALL) |r| {
            if (p.replaced.has(r)) try p.compileRole(p.pc_cand, .cand, r, &p.cand_psos);
        }
    }

    fn armPsos(p: *const Bench, arm: ArmKind) *const ArmPsos {
        return switch (arm) {
            .base => &p.base_psos,
            .copy => &p.copy_psos,
            .cand => &p.cand_psos,
        };
    }

    fn encodeOneRole(p: *Bench, enc: *qs.Encoder, arm: ArmKind, r: Role, lw: *const LayerWeights, bank: *const MoeBank, h_in: qs.Tensor, h_next: qs.Tensor, prev_br: qs.Tensor, inj_in: qs.Tensor, inj_out: qs.Tensor, hc_idx: usize) !void {
        const psos = p.armPsos(arm);
        const use_cand = (arm == .cand and p.replaced.has(r));
        const m = p.cfg.verify_m;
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
            .attn_rot => {
                if (use_cand) {
                    try CandApi.encodeHint8RotWithPso(enc, psos.attn_rot, p.mixed, p.x_rot);
                } else {
                    try BaseApi.encodeHint8RotWithPso(enc, psos.attn_rot, p.mixed, p.x_rot);
                }
            },
            .gdn_in => {
                if (use_cand) {
                    try CandApi.encodeGemvWithPso(enc, psos.gdn_in, &p.fc_gdn_in, p.cfg.pack, p.x_rot, lw.qkvz_w, lw.qkvz_ms, lw.qkvz_s, p.qkvz);
                } else {
                    try BaseApi.encodeGemvWithPso(enc, psos.gdn_in, &p.fc_gdn_in, p.cfg.pack, p.x_rot, lw.qkvz_w, lw.qkvz_ms, lw.qkvz_s, p.qkvz);
                }
            },
            .gdn_step => {
                if (use_cand) {
                    try CandApi.encodeGdnStepVerLinWithPso(enc, psos.gdn_step, lw, p.qkvz, p.mixed, p.gdn_q_scale, p.gdn_k_scale, p.gdn_y, p.pk, p.pv, p.pg, p.conv_replay);
                } else {
                    try BaseApi.encodeGdnStepVerLinWithPso(enc, psos.gdn_step, lw, p.qkvz, p.mixed, p.gdn_q_scale, p.gdn_k_scale, p.gdn_y, p.pk, p.pv, p.pg, p.conv_replay);
                }
            },
            .gdn_ng => {
                if (use_cand) {
                    try CandApi.encodeGdnNgWithPso(enc, psos.gdn_ng, lw, p.gdn_y, p.qkvz, p.y_rot);
                } else {
                    try BaseApi.encodeGdnNgWithPso(enc, psos.gdn_ng, lw, p.gdn_y, p.qkvz, p.y_rot);
                }
            },
            .gdn_out => {
                if (use_cand) {
                    try CandApi.encodeGemvWithPso(enc, psos.gdn_out, &p.fc_gdn_out, p.cfg.pack, p.y_rot, lw.out_w, lw.out_ms, lw.out_s, p.br_out);
                } else {
                    try BaseApi.encodeGemvWithPso(enc, psos.gdn_out, &p.fc_gdn_out, p.cfg.pack, p.y_rot, lw.out_w, lw.out_ms, lw.out_s, p.br_out);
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
                    try CandApi.encodeMoeS1WithPso(enc, psos.moe_s1, &p.fc_moe_s1, p.cfg.pack, m, lw, bank, p.x_rot, p.r_logits, p.inds, p.scores, p.sw_f32);
                } else {
                    try BaseApi.encodeMoeS1WithPso(enc, psos.moe_s1, &p.fc_moe_s1, p.cfg.pack, m, lw, bank, p.x_rot, p.r_logits, p.inds, p.scores, p.sw_f32);
                }
            },
            .moe_mid => {
                if (use_cand) {
                    try CandApi.encodeMoeMidWithPso(enc, psos.moe_mid, &p.fc_moe_mid, m, p.sw_f32, p.act_out);
                } else {
                    try BaseApi.encodeMoeMidWithPso(enc, psos.moe_mid, &p.fc_moe_mid, m, p.sw_f32, p.act_out);
                }
            },
            .moe_s2 => {
                if (use_cand) {
                    try CandApi.encodeMoeS2WithPso(enc, psos.moe_s2, &p.fc_moe_s2, p.cfg.pack, m, lw, bank, p.act_out, p.inds, p.scores, p.sg_logit, p.br_out);
                } else {
                    try BaseApi.encodeMoeS2WithPso(enc, psos.moe_s2, &p.fc_moe_s2, p.cfg.pack, m, lw, bank, p.act_out, p.inds, p.scores, p.sg_logit, p.br_out);
                }
            },
            else => unreachable,
        }
    }

    fn encodeLayerSteps(p: *Bench, enc: *qs.Encoder, arm: ArmKind, n_layers: usize) !void {
        for (0..n_layers) |step| {
            const li = step % pc.N_VERIFY_LAYERS;
            const lw = &p.layers[li];
            const bank = &p.moe_banks[li % pc.N_MOE_BANKS];
            const h_in = if (step == 0) p.h_init else p.h_a;
            const prev_br = if (step == 0) p.br_init else p.br_out;
            const prev_inj = if (step == 0) p.inj_init else p.inj_a;

            // 1. HC1 L1 -> bar -> HC1 L2 -> bar
            try p.encodeOneRole(enc, arm, .hc_l1, lw, bank, h_in, p.h_b, prev_br, prev_inj, p.inj_b, 0);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .hc_l2, lw, bank, p.h_b, p.h_a, prev_br, prev_inj, p.inj_b, 0);
            enc.memoryBarrierBuffers();

            // 2. Hint8Rot -> bar -> GDN in GEMV -> bar
            try p.encodeOneRole(enc, arm, .attn_rot, lw, bank, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .gdn_in, lw, bank, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();

            // 3. GDN verify linear step -> bar -> NormGate Rot -> bar -> GDN out -> bar
            try p.encodeOneRole(enc, arm, .gdn_step, lw, bank, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .gdn_ng, lw, bank, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .gdn_out, lw, bank, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 0);
            enc.memoryBarrierBuffers();

            // 4. HC2 L1 -> bar -> HC2 L2 -> bar
            try p.encodeOneRole(enc, arm, .hc_l1, lw, bank, p.h_b, p.h_a, p.br_out, p.inj_b, p.inj_a, 1);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .hc_l2, lw, bank, p.h_a, p.h_b, p.br_out, p.inj_b, p.inj_a, 1);
            enc.memoryBarrierBuffers();

            // 5. Router -> bar -> MoE S1 -> bar -> Mid -> bar -> MoE S2 -> bar
            try p.encodeOneRole(enc, arm, .router, lw, bank, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .moe_s1, lw, bank, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .moe_mid, lw, bank, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1);
            enc.memoryBarrierBuffers();
            try p.encodeOneRole(enc, arm, .moe_s2, lw, bank, p.h_a, p.h_b, p.br_out, p.inj_a, p.inj_b, 1);
            enc.memoryBarrierBuffers();
        }
    }

    fn runLayerBatch(p: *Bench, arm: ArmKind, n_layers: usize) !void {
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        try p.encodeLayerSteps(&enc, arm, n_layers);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const ExpectedLaunch = struct {
        fn_name: []const u8,
        grid: [3]u32,
        tg: [3]u32,
        barrier_before: bool,
    };

    fn verifyServedLaunchList(p: *Bench, arm: ArmKind) !usize {
        var rg = qs.ReplayGraph.init(p.allocator);
        defer rg.deinit();
        var enc: qs.Encoder = .{ .vt = p.ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&rg);
        try p.encodeLayerSteps(&enc, arm, 2);
        try enc.attachRecorder(null);

        const pack = p.cfg.pack;
        const m = p.cfg.verify_m;
        const use_cand_l1 = (arm == .cand and p.replaced.has(.hc_l1));
        const l1_gt = if (use_cand_l1) CandApi.l1GridTg(pack, m) else BaseApi.l1GridTg(pack, m);
        const l1_fn = BaseApi.hcL1Bundle(pack).fn_name_z;
        const l2_fn = BaseApi.hcL2Bundle(pack, m).fn_name_z;
        const rot_fn = p.base_rot_bundle.fn_name_z;
        const gemv_fn = BaseApi.gemvBundle(pack, m).fn_name_z;
        const step_fn = (try BaseApi.gdnStepBundle(m)).fn_name_z;
        const ng_fn = BaseApi.gdnNgBundle().fn_name_z;
        const rtr_fn = BaseApi.routerBundle().fn_name_z;
        const s1_fn = BaseApi.moeS1Bundle(pack).fn_name_z;
        const mid_fn = BaseApi.moeMidBundle().fn_name_z;
        const s2_fn = BaseApi.moeS2Bundle(pack).fn_name_z;

        const exp = [_]ExpectedLaunch{
            .{ .fn_name = l1_fn, .grid = l1_gt.grid, .tg = l1_gt.tg, .barrier_before = true },
            .{ .fn_name = l2_fn, .grid = .{ 128, 1, 1 }, .tg = .{ 256, 1, 1 }, .barrier_before = true },
            .{ .fn_name = rot_fn, .grid = .{ 2, m, 1 }, .tg = .{ 128, 1, 1 }, .barrier_before = true },
            .{ .fn_name = gemv_fn, .grid = .{ 1536, 1, 1 }, .tg = .{ 32, 4, 1 }, .barrier_before = true },
            .{ .fn_name = step_fn, .grid = .{ 4, 32, 1 }, .tg = .{ 32, 8, 1 }, .barrier_before = true },
            .{ .fn_name = ng_fn, .grid = .{ 16, m, 1 }, .tg = .{ 32, 1, 1 }, .barrier_before = true },
            .{ .fn_name = gemv_fn, .grid = .{ 256, 1, 1 }, .tg = .{ 32, 4, 1 }, .barrier_before = true },
            .{ .fn_name = l1_fn, .grid = l1_gt.grid, .tg = l1_gt.tg, .barrier_before = true },
            .{ .fn_name = l2_fn, .grid = .{ 128, 1, 1 }, .tg = .{ 256, 1, 1 }, .barrier_before = true },
            .{ .fn_name = rtr_fn, .grid = .{ 265, m, 1 }, .tg = .{ 32, 1, 1 }, .barrier_before = true },
            .{ .fn_name = s1_fn, .grid = .{ m, 128, 9 }, .tg = .{ 32, 4, 1 }, .barrier_before = true },
            .{ .fn_name = mid_fn, .grid = .{ 2, m * 9, 1 }, .tg = .{ 32, 1, 1 }, .barrier_before = true },
            .{ .fn_name = s2_fn, .grid = .{ m, 256, 1 }, .tg = .{ 32, 8, 1 }, .barrier_before = true },
        };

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

    fn runAloneBatch(p: *Bench, arm: ArmKind, n_slots: usize) !void {
        var cb = try p.ctx.beginCommandBuffer(true);
        var enc = try cb.beginComputeConcurrent();
        for (0..n_slots) |step| {
            const li = step % pc.N_VERIFY_LAYERS;
            const lw = &p.layers[li];
            const bank = &p.moe_banks[li % pc.N_MOE_BANKS];
            for (Role.VERIFY_ALL) |r| {
                if (p.replaced.has(r)) {
                    try p.encodeOneRole(&enc, arm, r, lw, bank, p.h_init, p.h_b, p.br_init, p.inj_init, p.inj_b, 0);
                    enc.memoryBarrierBuffers();
                }
            }
        }
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn runLayer(p: *Bench, arm: ArmKind) !void {
        try p.runLayerBatch(arm, pc.N_VERIFY_LAYERS);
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

        var b: Bench = .{
            .allocator = allocator,
            .cfg = cfg,
            .replaced = .{},
            .base_rot_bundle = undefined,
            .cand_rot_bundle = undefined,
            .ctx = ctx,
            .arena = arena,
            .pc_shared = pc_shared,
            .pc_base = pc_base,
            .pc_copy = pc_copy,
            .pc_cand = pc_cand,
        };
        try b.initWeightsAndScratch();
        b.base_rot_bundle = try BaseApi.captureHint8RotBundle(allocator, b.mixed, b.x_rot);
        b.cand_rot_bundle = try CandApi.captureHint8RotBundle(allocator, b.mixed, b.x_rot);
        b.replaced = try detectReplacedRoles(cfg, b.base_rot_bundle, b.cand_rot_bundle);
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

    fn outputs(p: *const Bench) [3 + 2 * pc.N_VERIFY_LAYERS]mb.ParityBuffer {
        var out: [3 + 2 * pc.N_VERIFY_LAYERS]mb.ParityBuffer = undefined;
        out[0] = .{ .name = "h_a", .bytes = pc.bytes(p.h_a) };
        out[1] = .{ .name = "br_out", .bytes = pc.bytes(p.br_out) };
        out[2] = .{ .name = "inj_a", .bytes = pc.bytes(p.inj_a) };
        for (0..pc.N_VERIFY_LAYERS) |li| {
            out[3 + 2 * li] = .{ .name = "conv_out", .bytes = pc.bytes(p.layers[li].conv_out) };
            out[3 + 2 * li + 1] = .{ .name = "state_out", .bytes = pc.bytes(p.layers[li].state_out) };
        }
        return out;
    }

    /// Exact buffers written by a `batch = 1` (`step = 0`) call (`PairedGate.time` parity).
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
    const m = cfg.verify_m;
    var dev_buf: [128]u8 = undefined;
    const dev_name = cs.deviceName(&dev_buf);

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();
    const tx = try arena.allocTensor(&.{ @intCast(m), pc.HIDDEN }, .bfloat16);
    const txr = try arena.allocTensor(&.{ @intCast(m), pc.HIDDEN }, .bfloat16);
    const base_rot = try BaseApi.captureHint8RotBundle(allocator, tx, txr);
    const cand_rot = try CandApi.captureHint8RotBundle(allocator, tx, txr);

    std.debug.print(
        "\n[LAYER-JUDGE-CODESIZE] mode=verify m={d} pack={s} device=\"{s}\"\n",
        .{ m, cfg.pack.name(), dev_name },
    );
    std.debug.print("  {s:<12} {s:<58} {s:>8} {s:>8} {s:>8} {s:>6} {s}\n", .{
        "role", "kernel", "base_B", "cand_B", "delta_B", "maxTG", "status",
    });

    const Entry = struct {
        label: []const u8,
        base_b: qs.KernelBundle,
        cand_b: qs.KernelBundle,
        base_fc: ?qs.FnConstants,
        cand_fc: ?qs.FnConstants,
    };

    const pack = cfg.pack;
    const entries = [_]Entry{
        .{ .label = "hc_l1", .base_b = BaseApi.hcL1Bundle(pack), .cand_b = CandApi.hcL1Bundle(pack), .base_fc = try BaseApi.fcHcL1(pack, m), .cand_fc = try CandApi.fcHcL1(pack, m) },
        .{ .label = "hc_l2", .base_b = BaseApi.hcL2Bundle(pack, m), .cand_b = CandApi.hcL2Bundle(pack, m), .base_fc = try BaseApi.fcHcL2(pack, m), .cand_fc = try CandApi.fcHcL2(pack, m) },
        .{ .label = "gdn_rot", .base_b = base_rot, .cand_b = cand_rot, .base_fc = null, .cand_fc = null },
        .{ .label = "gdn_in", .base_b = BaseApi.gemvBundle(pack, m), .cand_b = CandApi.gemvBundle(pack, m), .base_fc = try BaseApi.fcGemv(pack, pc.HINT_GDN_N, pc.HIDDEN), .cand_fc = try CandApi.fcGemv(pack, pc.HINT_GDN_N, pc.HIDDEN) },
        .{ .label = "gdn_step", .base_b = try BaseApi.gdnStepBundle(m), .cand_b = try CandApi.gdnStepBundle(m), .base_fc = null, .cand_fc = null },
        .{ .label = "gdn_ng", .base_b = BaseApi.gdnNgBundle(), .cand_b = CandApi.gdnNgBundle(), .base_fc = try BaseApi.fcGdnNg(), .cand_fc = try CandApi.fcGdnNg() },
        .{ .label = "gdn_out", .base_b = BaseApi.gemvBundle(pack, m), .cand_b = CandApi.gemvBundle(pack, m), .base_fc = try BaseApi.fcGemv(pack, pc.HIDDEN, pc.GDN_Z), .cand_fc = try CandApi.fcGemv(pack, pc.HIDDEN, pc.GDN_Z) },
        .{ .label = "router", .base_b = BaseApi.routerBundle(), .cand_b = CandApi.routerBundle(), .base_fc = null, .cand_fc = null },
        .{ .label = "moe_s1", .base_b = BaseApi.moeS1Bundle(pack), .cand_b = CandApi.moeS1Bundle(pack), .base_fc = try BaseApi.fcMoeS1(m), .cand_fc = try CandApi.fcMoeS1(m) },
        .{ .label = "moe_mid", .base_b = BaseApi.moeMidBundle(), .cand_b = CandApi.moeMidBundle(), .base_fc = try BaseApi.fcMoeMid(), .cand_fc = try CandApi.fcMoeMid() },
        .{ .label = "moe_s2", .base_b = BaseApi.moeS2Bundle(pack), .cand_b = CandApi.moeS2Bundle(pack), .base_fc = try BaseApi.fcMoeS2(m), .cand_fc = try CandApi.fcMoeS2(m) },
    };

    var total_base: u64 = 0;
    var total_cand: u64 = 0;
    var changed_count: usize = 0;
    for (entries) |e| {
        const sb = try cs.measureBundle(allocator, io, e.base_b, if (e.base_fc) |*f| f else null);
        const same_fc = if (e.base_fc != null and e.cand_fc != null) fcEqual(e.base_fc.?, e.cand_fc.?) else true;
        const same_src = pc.bundlesEqual(e.base_b, e.cand_b) and same_fc;
        const sc = if (same_src) sb else try cs.measureBundle(allocator, io, e.cand_b, if (e.cand_fc) |*f| f else null);
        total_base += sb.text_bytes;
        total_cand += sc.text_bytes;
        const delta: i64 = @as(i64, @intCast(sc.text_bytes)) - @as(i64, @intCast(sb.text_bytes));
        const status: []const u8 = if (same_src) "same" else blk: {
            changed_count += 1;
            break :blk if (delta < 0) "SMALLER" else if (delta > 0) "LARGER" else "CHANGED_EQ";
        };
        var dbuf: [24]u8 = undefined;
        const dstr = if (delta >= 0) try std.fmt.bufPrint(&dbuf, "+{d}", .{delta}) else try std.fmt.bufPrint(&dbuf, "{d}", .{delta});
        std.debug.print("  {s:<12} {s:<58} {d:>8} {d:>8} {s:>8} {d:>6} {s}\n", .{
            e.label, e.cand_b.fn_name_z, sb.text_bytes, sc.text_bytes, dstr, sc.max_tg_threads, status,
        });
    }

    const total_delta: i64 = @as(i64, @intCast(total_cand)) - @as(i64, @intCast(total_base));
    const pct: f64 = if (total_base > 0) (@as(f64, @floatFromInt(total_delta)) * 100.0) / @as(f64, @floatFromInt(total_base)) else 0.0;
    const d_sgn: []const u8 = if (total_delta >= 0) "+" else "";
    const p_sgn: []const u8 = if (pct >= 0.0) "+" else "";
    std.debug.print(
        "[LAYER-JUDGE-CODESIZE-TOTAL] mode=verify m={d} pack={s} pipelines={d} changed={d} base_B={d} cand_B={d} delta_B={s}{d} delta_pct={s}{d:.2}%\n",
        .{ m, cfg.pack.name(), entries.len, changed_count, total_base, total_cand, d_sgn, total_delta, p_sgn, pct },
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

    var rbuf: [192]u8 = undefined;
    std.debug.print(
        "[LAYER-JUDGE-BITS] mode=verify m={d} pack={s} roles={s} 3 arms (base, copy, cand; {d} chained layers), {d} bytes checked, 0 differ\n",
        .{ cfg.verify_m, cfg.pack.name(), b.replaced.formatList(&rbuf), pc.N_VERIFY_LAYERS, total_bytes },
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
    try std.testing.expectEqual(n_launches_base, n_launches_cand);

    try b.runLayerBase();
    try b.runLayerCopy();
    try b.runLayerCand();
    if (cfg.run_solo) {
        try b.runAloneBatch(.base, pc.N_VERIFY_LAYERS);
        try b.runAloneBatch(.cand, pc.N_VERIFY_LAYERS);
    }

    const rt_jit = b.ctx.dev.runtimeCompileCount() - c3;
    try std.testing.expectEqual(@as(u64, 0), rt_jit);

    var rbuf: [192]u8 = undefined;
    std.debug.print(
        "[LAYER-JUDGE-LAUNCHES] mode=verify m={d} pack={s} matched {d} served launches+grids+tgs+waits on base+cand\n",
        .{ cfg.verify_m, cfg.pack.name(), n_launches_base },
    );
    std.debug.print(
        "[LAYER-JUDGE-CONTROL] mode=verify m={d} pack={s} roles={s} disjoint MSL+PSOs (shared={d} base={d} copy={d} cand={d}), rt_jit=0\n",
        .{ cfg.verify_m, cfg.pack.name(), b.replaced.formatList(&rbuf), c0, c1 - c0, c2 - c1, c3 - c2 },
    );
}

pub fn runPaired() !void {
    const allocator = std.testing.allocator;
    const cfg = try JudgeConfig.fromEnv();
    const m = cfg.verify_m;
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
        try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Sub.oneCopy, &p_outs, "build_only_ver_ctrl", .{});
        try mb.verifySameBufferParitySubmit(allocator, &b, Sub.oneBase, Sub.oneCand, &p_outs, "build_only_ver_cand", .{});
        if (cfg.run_solo) {
            try b.runAloneBatch(.base, pc.N_VERIFY_LAYERS);
            try b.runAloneBatch(.cand, pc.N_VERIFY_LAYERS);
        }
        try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
        mb.count(.candidate);
        try mb.done();
        var rbuf: [192]u8 = undefined;
        std.debug.print(
            "[LAYER-JUDGE-BUILD-ONLY] mode=verify m={d} pack={s} roles={s} PairedGate.build + untimed parity OK (no timing, rt_jit=0)\n",
            .{ m, cfg.pack.name(), b.replaced.formatList(&rbuf) },
        );
        return;
    }

    try b.runLayerBase();

    var ctrl_buf: [64]u8 = undefined;
    var alone_ctrl_buf: [64]u8 = undefined;
    var layer_buf: [64]u8 = undefined;
    var alone_buf: [64]u8 = undefined;
    const ctrl_label = try std.fmt.bufPrint(&ctrl_buf, "base vs copy (ver_m{d}_{s})", .{ m, cfg.pack.name() });
    const alone_ctrl_label = try std.fmt.bufPrint(&alone_ctrl_buf, "base vs copy (alone_m{d}_{s})", .{ m, cfg.pack.name() });
    const layer_label = try std.fmt.bufPrint(&layer_buf, "ver_m{d}_{s}_cand_vs_base", .{ m, cfg.pack.name() });
    const alone_label = try std.fmt.bufPrint(&alone_buf, "alone_m{d}_{s}_cand_vs_base", .{ m, cfg.pack.name() });

    const layer_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_500_000.0,
        .initial_batch = pc.N_VERIFY_LAYERS,
        .max_batch = 2 * pc.N_VERIFY_LAYERS,
        .max_noise_retries = 0,
    };
    const alone_cfg: mb.GateConfig = .{
        .rounds = 5,
        .min_cb_ns = 1_000_000.0,
        .initial_batch = pc.N_VERIFY_LAYERS * pc.ALONE_REPS,
        .max_batch = pc.N_VERIFY_LAYERS * 32,
        .max_noise_retries = 0,
    };

    const jit0 = b.ctx.dev.runtimeCompileCount();
    _ = try gate.time(allocator, .control, ctrl_label, &b, Bench.subLayerBase, Bench.subLayerCopy, &p_outs, layer_cfg);
    _ = try gate.time(allocator, .pair, layer_label, &b, Bench.subLayerBase, Bench.subLayerCand, &p_outs, layer_cfg);
    if (cfg.run_solo) {
        _ = try gate.time(allocator, .control, alone_ctrl_label, &b, Bench.subAloneBase, Bench.subAloneCopy, &.{}, alone_cfg);
        _ = try gate.time(allocator, .pair, alone_label, &b, Bench.subAloneBase, Bench.subAloneCand, &.{}, alone_cfg);
    }

    const expected_pairs: usize = 1 + @as(usize, @intFromBool(cfg.run_solo));
    try gate.finish(expected_pairs, "layer_judge_verify");
    try std.testing.expectEqual(jit0, b.ctx.dev.runtimeCompileCount());
    try mb.done();
}
