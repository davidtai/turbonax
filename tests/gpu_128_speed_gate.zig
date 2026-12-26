// SPDX-License-Identifier: Apache-2.0
//! Unified Standard `-Dmicrobench` 25-Row Winners Speed Gate for `davidtai/turbonax#128`:
//!   - Item 1 (`gdn_verify_1disp_split4`, 3 rows): linear speculative verify `TL = {2, 4, 8}`
//!     — `main` 16-TG 1-dispatch vs 128-TG split-DV + `GdnNormGateRotCore`.
//!   - Item 2 (`gdn_bf16_norm_gate_strided_z`, 6 rows): joined `qkvz` (`z_stride=12288, z_off=8192`)
//!     `M = {1, 8, 64, 512, 4096, 16384}` vs `stridedSliceCopyBf16 + encodeBf16GdnNormGate`.
//!   - Item 4 (`oq4e_sdpa_combine`, 8 rows): Plan 1 (`K=128, 512, 1023`) and Plan 2
//!     (`K=1024, 2048, 4096`) at `M = {1, 4, 8}` — verbatim `origin/main` 16-TG combine vs
//!     coalesced `p1` `float4` + 64-TG 4-way `D=256` split combine.
//!   - Item 5a (`qsa_attn_prefill_qkv_prep_bf16`, 4 rows): `M = {64, 256, 1024, 2048}` vs
//!     6-dispatch dense prefill prep.
//!   - Item 5b (`dflash2_kv_norm_rope_ring_bf16`, 4 rows): `B = {1 nowrap, 3 wrap, 8 wrap, 64 wrap}`
//!     vs `encodeKvNormRopeWithPso + copyStrided` circular ring write.
//!
//! Runs Phase 1 (1-round smoke & same-buffer 0-ULP parity across all 25 rows, stopping on first
//! failure), then Phase 2 (full multi-round `-Dmicrobench` timing across all 25 rows enforcing
//! `SpeedGate` + strict `<= 0.25%` regression ceiling).

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const qsa = @import("turbonax_qsa");
const dflash2 = @import("turbonax_dflash2");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

const op_contract = qs.op_contract;

const MAIN_OQ4E_SDPA_HEADER = @embedFile("data/qsa_oq4e_attn_decode_main_ref.qkh.hpp");
const MAX_LOSS_FRAC: f64 = 0.0025; // Strict 0.25% ceiling

fn f32ToBf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0x7FC0;
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn fillBf16Rand(dst: []u16, seed: u64, scale: f32) void {
    var x = seed;
    for (dst) |*v| {
        x = harness.splitmix64(x);
        const u: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = f32ToBf16Bits(u * scale);
    }
}

fn viewContig(t: qs.Tensor, shape: []const i32) qs.Tensor {
    var out = qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), shape, t.dtype) catch unreachable;
    out.owner = t.owner;
    return out;
}

fn tensorBytes(t: qs.Tensor) []u8 {
    const raw: [*]u8 = @ptrCast(t.hostPtr().?);
    return raw[0..t.nbytes()];
}

fn viewBhsdFromMhd(t: qs.Tensor, m: i32, h: i32, d: i32) qs.Tensor {
    var out = t;
    out.ndim = 4;
    out.shape = .{ 1, h, m, d, 0, 0, 0, 0 };
    out.strides = .{
        @as(i64, m) * @as(i64, h) * @as(i64, d),
        @as(i64, d),
        @as(i64, h) * @as(i64, d),
        1,
        0,
        0,
        0,
        0,
    };
    return out;
}

// ── Verbatim `origin/main` (`d4fc87f`) oQ4e Dense SDPA Control Arm (Item 4) ──

const MainSdpaRoute = enum(u8) { metal };
const MainChainsArg = enum(u8) { queries, keys, values, maxs, sums, third };
const MainCombineArg = enum(u8) { maxs, sums, third, gate_sig, out };
const MainChainsDims = struct { rows: u32, kv_max_seq: u32 };
const MainCombineDims = struct { rows: u32 };

fn roExact(dt: op_contract.DType, rank: u8) op_contract.ArgContract(MainSdpaRoute) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(rank), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}
fn woExact(dt: op_contract.DType, rank: u8) op_contract.ArgContract(MainSdpaRoute) {
    return .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(rank), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}
fn roAtLeast(dt: op_contract.DType) op_contract.ArgContract(MainSdpaRoute) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null };
}
fn woAtLeast(dt: op_contract.DType) op_contract.ArgContract(MainSdpaRoute) {
    return .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(dt), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null };
}

fn validateMainP1Chains(facts: *const op_contract.Facts(MainChainsArg), n_keys: u32) op_contract.Error!op_contract.Need(MainChainsArg, MainChainsDims) {
    const qf = facts.get(.queries) orelse return error.InvalidShape;
    const kf = facts.get(.keys) orelse return error.InvalidShape;
    const vf = facts.get(.values) orelse return error.InvalidShape;
    const rows = try op_contract.checkedPosDimU32(qf.shape[2]);
    const kv_max_seq = try op_contract.checkedPosDimU32(kf.shape[2]);
    if (rows > 16 or n_keys < rows or n_keys > kv_max_seq or vf.shape[2] != kf.shape[2]) return error.InvalidShape;
    const ms_need: u64 = @as(u64, rows) * 16 * 32;
    const kv_elems: u64 = @as(u64, 2 * 256) * kv_max_seq;
    return .{
        .dims = .{ .rows = rows, .kv_max_seq = kv_max_seq },
        .elems = .init(.{
            .queries = @as(u64, rows) * 16 * 256,
            .keys = kv_elems,
            .values = kv_elems,
            .maxs = ms_need,
            .sums = ms_need,
            .third = ms_need * 256,
        }),
    };
}

fn validateMainP2Chains(facts: *const op_contract.Facts(MainChainsArg), n_keys: u32) op_contract.Error!op_contract.Need(MainChainsArg, MainChainsDims) {
    const qf = facts.get(.queries) orelse return error.InvalidShape;
    const kf = facts.get(.keys) orelse return error.InvalidShape;
    const vf = facts.get(.values) orelse return error.InvalidShape;
    const rows = try op_contract.checkedPosDimU32(qf.shape[2]);
    const kv_max_seq = try op_contract.checkedPosDimU32(kf.shape[2]);
    if (rows > 16 or n_keys < rows or n_keys > kv_max_seq or vf.shape[2] != kf.shape[2]) return error.InvalidShape;
    const ms_need: u64 = @as(u64, rows) * 16 * 128;
    const kv_elems: u64 = @as(u64, 2 * 256) * kv_max_seq;
    return .{
        .dims = .{ .rows = rows, .kv_max_seq = kv_max_seq },
        .elems = .init(.{
            .queries = @as(u64, rows) * 16 * 256,
            .keys = kv_elems,
            .values = kv_elems,
            .maxs = ms_need,
            .sums = ms_need,
            .third = ms_need * 256,
        }),
    };
}

fn validateMainCombine(comptime blocks: u64) fn (*const op_contract.Facts(MainCombineArg), void) op_contract.Error!op_contract.Need(MainCombineArg, MainCombineDims) {
    return struct {
        fn run(facts: *const op_contract.Facts(MainCombineArg), _: void) op_contract.Error!op_contract.Need(MainCombineArg, MainCombineDims) {
            const gf = facts.get(.gate_sig) orelse return error.InvalidShape;
            const of = facts.get(.out) orelse return error.InvalidShape;
            const rows = try op_contract.checkedPosDimU32(gf.shape[0]);
            if (rows > 16 or gf.shape[1] != 16 * 256 or of.shape[0] != rows or of.shape[1] != 16 * 256) return error.InvalidShape;
            const ms_need: u64 = @as(u64, rows) * 16 * blocks;
            return .{
                .dims = .{ .rows = rows },
                .elems = .init(.{
                    .maxs = ms_need,
                    .sums = ms_need,
                    .third = ms_need * 256,
                    .gate_sig = @as(u64, rows) * 16 * 256,
                    .out = @as(u64, rows) * 16 * 256,
                }),
            };
        }
    }.run;
}

const MAIN_P1_CHAINS_FN: [:0]const u8 = "qs_ref_main__qsa_oq4e_dense_sdpa_p1_chains_bf16";
const MAIN_P1_COMBINE_FN: [:0]const u8 = "qs_ref_main__qsa_oq4e_dense_sdpa_p1_combine_bf16";
const MAIN_P2_CHAINS_FN: [:0]const u8 = "qs_ref_main__qsa_oq4e_dense_sdpa_p2_chains_bf16";
const MAIN_P2_COMBINE_FN: [:0]const u8 = "qs_ref_main__qsa_oq4e_dense_sdpa_p2_combine_bf16";

const MAIN_P1_CHAINS_CONTRACT: op_contract.OpContract(MainChainsArg, MainSdpaRoute, u32, MainChainsDims) = .{
    .args = .init(.{
        .queries = roExact(.bfloat16, 4),
        .keys = roExact(.bfloat16, 4),
        .values = roExact(.bfloat16, 4),
        .maxs = woAtLeast(.float32),
        .sums = woAtLeast(.float32),
        .third = woAtLeast(.float32),
    }),
    .kernels = .init(.{ .metal = &.{MAIN_P1_CHAINS_FN} }),
    .dims = validateMainP1Chains,
};
const MAIN_P1_COMBINE_CONTRACT: op_contract.OpContract(MainCombineArg, MainSdpaRoute, void, MainCombineDims) = .{
    .args = .init(.{
        .maxs = roAtLeast(.float32),
        .sums = roAtLeast(.float32),
        .third = roAtLeast(.float32),
        .gate_sig = roExact(.bfloat16, 2),
        .out = woExact(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{MAIN_P1_COMBINE_FN} }),
    .dims = validateMainCombine(32),
};
const MAIN_P2_CHAINS_CONTRACT: op_contract.OpContract(MainChainsArg, MainSdpaRoute, u32, MainChainsDims) = .{
    .args = .init(.{
        .queries = roExact(.bfloat16, 4),
        .keys = roExact(.bfloat16, 4),
        .values = roExact(.bfloat16, 4),
        .maxs = woAtLeast(.float32),
        .sums = woAtLeast(.float32),
        .third = woAtLeast(.bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{MAIN_P2_CHAINS_FN} }),
    .dims = validateMainP2Chains,
};
const MAIN_P2_COMBINE_CONTRACT: op_contract.OpContract(MainCombineArg, MainSdpaRoute, void, MainCombineDims) = .{
    .args = .init(.{
        .maxs = roAtLeast(.float32),
        .sums = roAtLeast(.float32),
        .third = roAtLeast(.bfloat16),
        .gate_sig = roExact(.bfloat16, 2),
        .out = woExact(.bfloat16, 2),
    }),
    .kernels = .init(.{ .metal = &.{MAIN_P2_COMBINE_FN} }),
    .dims = validateMainCombine(128),
};

const MainSdpaPsos = struct {
    p1_chains: qs.Pipeline,
    p1_combine: qs.Pipeline,
    p2_chains: qs.Pipeline,
    p2_combine: qs.Pipeline,

    fn compile(allocator: std.mem.Allocator, ctx: *qs.Context) !MainSdpaPsos {
        const gen_msl = fusion_gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_msl;
        const cut_marker = "// Inlined KGDAG core/hook headers:";
        const cut_idx = std.mem.indexOf(u8, gen_msl, cut_marker) orelse return error.MissingPrelude;
        const prelude = gen_msl[0..cut_idx];
        const wrappers =
            \\struct MainRefChainsParams {
            \\    uint32_t rows;
            \\    uint32_t n_keys;
            \\    uint32_t kv_max_seq;
            \\    uint32_t h_total;
            \\    float scale;
            \\    uint32_t q_row_off;
            \\    uint32_t q_total_rows;
            \\};
            \\struct MainRefCombineParams {
            \\    uint32_t h_total;
            \\    uint32_t out_row_off;
            \\};
            \\struct MainRefP1ChainsB {
            \\    const device qs_bf16* qs__op_queries;
            \\    const device qs_bf16* qs__op_keys;
            \\    const device qs_bf16* qs__op_values;
            \\    device float* qs__op_maxs;
            \\    device float* qs__op_sums;
            \\    device float* qs__op_outs;
            \\};
            \\struct MainRefP1ChainsBind { typedef ::qs_hooks::AttnDenseSdpaPlan1ChainsHook in_t; typedef ::qs_hooks::AttnDenseSdpaPlan1ChainsStore store_t; };
            \\QS_KERNEL qs_ref_main__qsa_oq4e_dense_sdpa_p1_chains_bf16(
            \\    QS_BUF_IN(qs_bf16, qs__op_queries, 0),
            \\    QS_BUF_IN(qs_bf16, qs__op_keys, 1),
            \\    QS_BUF_IN(qs_bf16, qs__op_values, 2),
            \\    QS_BUF_OUT(float, qs__op_maxs, 3),
            \\    QS_BUF_OUT(float, qs__op_sums, 4),
            \\    QS_BUF_OUT(float, qs__op_outs, 5),
            \\    QS_PARAM(MainRefChainsParams, qs__params, 6)
            \\    QS_METAL_MIN_ATTRS
            \\) {
            \\    MainRefP1ChainsB qs__b = { qs__op_queries, qs__op_keys, qs__op_values, qs__op_maxs, qs__op_sums, qs__op_outs };
            \\    ::qs_cores::AttnOq4eDenseSdpaChainsCore::template run<MainRefP1ChainsBind>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
            \\}
            \\struct MainRefP1CombineB {
            \\    const device float* qs__op_maxs;
            \\    const device float* qs__op_sums;
            \\    const device float* qs__op_outs;
            \\    const device qs_bf16* qs__op_gate_sig;
            \\    device qs_bf16* qs__op_out;
            \\};
            \\struct MainRefP1CombineBind { typedef ::qs_hooks::AttnDenseSdpaPlan1CombineHook in_t; typedef ::qs_hooks::AttnDenseSdpaCombineStore store_t; };
            \\QS_KERNEL qs_ref_main__qsa_oq4e_dense_sdpa_p1_combine_bf16(
            \\    QS_BUF_IN(float, qs__op_maxs, 0),
            \\    QS_BUF_IN(float, qs__op_sums, 1),
            \\    QS_BUF_IN(float, qs__op_outs, 2),
            \\    QS_BUF_IN(qs_bf16, qs__op_gate_sig, 3),
            \\    QS_BUF_OUT(qs_bf16, qs__op_out, 4),
            \\    QS_PARAM(MainRefCombineParams, qs__params, 5)
            \\    QS_METAL_MIN_ATTRS
            \\) {
            \\    MainRefP1CombineB qs__b = { qs__op_maxs, qs__op_sums, qs__op_outs, qs__op_gate_sig, qs__op_out };
            \\    QS_SHARED(qs_u8, qs__tg_smem, 4096u) __attribute__((aligned(16)));
            \\    ::qs_cores::AttnOq4eDenseSdpaCombineCore::template run<MainRefP1CombineBind>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
            \\}
            \\struct MainRefP2ChainsB {
            \\    const device qs_bf16* qs__op_queries;
            \\    const device qs_bf16* qs__op_keys;
            \\    const device qs_bf16* qs__op_values;
            \\    device qs_bf16* qs__op_partials;
            \\    device float* qs__op_sums;
            \\    device float* qs__op_maxs;
            \\};
            \\struct MainRefP2ChainsBind { typedef ::qs_hooks::AttnDenseSdpaPlan2ChainsHook in_t; typedef ::qs_hooks::AttnDenseSdpaPlan2ChainsStore store_t; };
            \\QS_KERNEL qs_ref_main__qsa_oq4e_dense_sdpa_p2_chains_bf16(
            \\    QS_BUF_IN(qs_bf16, qs__op_queries, 0),
            \\    QS_BUF_IN(qs_bf16, qs__op_keys, 1),
            \\    QS_BUF_IN(qs_bf16, qs__op_values, 2),
            \\    QS_BUF_OUT(qs_bf16, qs__op_partials, 3),
            \\    QS_BUF_OUT(float, qs__op_sums, 4),
            \\    QS_BUF_OUT(float, qs__op_maxs, 5),
            \\    QS_PARAM(MainRefChainsParams, qs__params, 6)
            \\    QS_METAL_MIN_ATTRS
            \\) {
            \\    MainRefP2ChainsB qs__b = { qs__op_queries, qs__op_keys, qs__op_values, qs__op_partials, qs__op_sums, qs__op_maxs };
            \\    ::qs_cores::AttnOq4eDenseSdpaChainsCore::template run<MainRefP2ChainsBind>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
            \\}
            \\struct MainRefP2CombineB {
            \\    const device qs_bf16* qs__op_partials;
            \\    const device float* qs__op_sums;
            \\    const device float* qs__op_maxs;
            \\    const device qs_bf16* qs__op_gate_sig;
            \\    device qs_bf16* qs__op_out;
            \\};
            \\struct MainRefP2CombineBind { typedef ::qs_hooks::AttnDenseSdpaPlan2CombineHook in_t; typedef ::qs_hooks::AttnDenseSdpaCombineStore store_t; };
            \\QS_KERNEL qs_ref_main__qsa_oq4e_dense_sdpa_p2_combine_bf16(
            \\    QS_BUF_IN(qs_bf16, qs__op_partials, 0),
            \\    QS_BUF_IN(float, qs__op_sums, 1),
            \\    QS_BUF_IN(float, qs__op_maxs, 2),
            \\    QS_BUF_IN(qs_bf16, qs__op_gate_sig, 3),
            \\    QS_BUF_OUT(qs_bf16, qs__op_out, 4),
            \\    QS_PARAM(MainRefCombineParams, qs__params, 5)
            \\    QS_METAL_MIN_ATTRS
            \\) {
            \\    MainRefP2CombineB qs__b = { qs__op_partials, qs__op_sums, qs__op_maxs, qs__op_gate_sig, qs__op_out };
            \\    QS_SHARED(qs_u8, qs__tg_smem, 4096u) __attribute__((aligned(16)));
            \\    ::qs_cores::AttnOq4eDenseSdpaCombineCore::template run<MainRefP2CombineBind>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
            \\}
            \\
        ;
        const src = try std.mem.concatWithSentinel(allocator, u8, &.{ prelude, MAIN_OQ4E_SDPA_HEADER, wrappers }, 0);
        defer allocator.free(src);
        const mm = fusion_gen.qsa_oq4e_dense_sdpa_p1_combine_bf16_metal_math_mode;
        return .{
            .p1_chains = try ctx.pipelines.getOrCompile(ctx.dev, src, MAIN_P1_CHAINS_FN, mm),
            .p1_combine = try ctx.pipelines.getOrCompile(ctx.dev, src, MAIN_P1_COMBINE_FN, mm),
            .p2_chains = try ctx.pipelines.getOrCompile(ctx.dev, src, MAIN_P2_CHAINS_FN, mm),
            .p2_combine = try ctx.pipelines.getOrCompile(ctx.dev, src, MAIN_P2_COMBINE_FN, mm),
        };
    }

    fn encodeMainPlan1(self: *const MainSdpaPsos, enc: *qs.Encoder, spec: qsa.oq4e_attn_decode.DenseSdpaGateSpec) !void {
        const rows: u32 = @intCast(spec.queries.shape[2]);
        const outs = spec.scratch.p1_outs.?;
        const cf: op_contract.Facts(MainChainsArg) = .init(.{
            .queries = spec.queries.facts(),
            .keys = spec.kv_k_cache.facts(),
            .values = spec.kv_v_cache.facts(),
            .maxs = spec.scratch.maxs.facts(),
            .sums = spec.scratch.sums.facts(),
            .third = outs.facts(),
        });
        const vc = try op_contract.validate(&MAIN_P1_CHAINS_CONTRACT, .metal, &cf, spec.n_keys);
        const cp: qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaChainsParams = .{
            .rows = rows,
            .n_keys = spec.n_keys,
            .kv_max_seq = vc.dims.kv_max_seq,
            .h_total = 16,
            .scale = spec.scale,
            .q_row_off = 0,
            .q_total_rows = rows,
        };
        try enc.bindPipeline(vc.ticket(), self.p1_chains);
        try enc.setTensorReadOnly(spec.queries, 0);
        try enc.setTensorReadOnly(spec.kv_k_cache, 1);
        try enc.setTensorReadOnly(spec.kv_v_cache, 2);
        try enc.setTensor(spec.scratch.maxs, 3);
        try enc.setTensor(spec.scratch.sums, 4);
        try enc.setTensor(outs, 5);
        try enc.setValue(qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaChainsParams, &cp, 6);
        try enc.launchThreadgroups(vc.ticket(), .{ 32, 2, rows }, .{ 128, 1, 1 });
        enc.memoryBarrierBuffers();

        const mf: op_contract.Facts(MainCombineArg) = .init(.{
            .maxs = spec.scratch.maxs.facts(),
            .sums = spec.scratch.sums.facts(),
            .third = outs.facts(),
            .gate_sig = spec.gate_sig.facts(),
            .out = spec.out.facts(),
        });
        const vm = try op_contract.validate(&MAIN_P1_COMBINE_CONTRACT, .metal, &mf, {});
        const mp: qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaCombineParams = .{ .h_total = 16, .out_row_off = 0 };
        try enc.bindPipeline(vm.ticket(), self.p1_combine);
        try enc.setTensorReadOnly(spec.scratch.maxs, 0);
        try enc.setTensorReadOnly(spec.scratch.sums, 1);
        try enc.setTensorReadOnly(outs, 2);
        try enc.setTensorReadOnly(spec.gate_sig, 3);
        try enc.setTensor(spec.out, 4);
        try enc.setValue(qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaCombineParams, &mp, 5);
        try enc.launchThreadgroups(vm.ticket(), .{ 16, rows, 1 }, .{ 1024, 1, 1 });
    }

    fn encodeMainPlan2(self: *const MainSdpaPsos, enc: *qs.Encoder, spec: qsa.oq4e_attn_decode.DenseSdpaGateSpec) !void {
        const rows: u32 = @intCast(spec.queries.shape[2]);
        const partials = spec.scratch.p2_partials.?;
        const cf: op_contract.Facts(MainChainsArg) = .init(.{
            .queries = spec.queries.facts(),
            .keys = spec.kv_k_cache.facts(),
            .values = spec.kv_v_cache.facts(),
            .maxs = spec.scratch.maxs.facts(),
            .sums = spec.scratch.sums.facts(),
            .third = partials.facts(),
        });
        const vc = try op_contract.validate(&MAIN_P2_CHAINS_CONTRACT, .metal, &cf, spec.n_keys);
        const cp: qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaChainsParams = .{
            .rows = rows,
            .n_keys = spec.n_keys,
            .kv_max_seq = vc.dims.kv_max_seq,
            .h_total = 16,
            .scale = spec.scale,
            .q_row_off = 0,
            .q_total_rows = rows,
        };
        try enc.bindPipeline(vc.ticket(), self.p2_chains);
        try enc.setTensorReadOnly(spec.queries, 0);
        try enc.setTensorReadOnly(spec.kv_k_cache, 1);
        try enc.setTensorReadOnly(spec.kv_v_cache, 2);
        try enc.setTensor(partials, 3);
        try enc.setTensor(spec.scratch.sums, 4);
        try enc.setTensor(spec.scratch.maxs, 5);
        try enc.setValue(qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaChainsParams, &cp, 6);
        try enc.launchThreadgroups(vc.ticket(), .{ 2, 1, 128 * rows }, .{ 32, 8, 1 });
        enc.memoryBarrierBuffers();

        const mf: op_contract.Facts(MainCombineArg) = .init(.{
            .maxs = spec.scratch.maxs.facts(),
            .sums = spec.scratch.sums.facts(),
            .third = partials.facts(),
            .gate_sig = spec.gate_sig.facts(),
            .out = spec.out.facts(),
        });
        const vm = try op_contract.validate(&MAIN_P2_COMBINE_CONTRACT, .metal, &mf, {});
        const mp: qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaCombineParams = .{ .h_total = 16, .out_row_off = 0 };
        try enc.bindPipeline(vm.ticket(), self.p2_combine);
        try enc.setTensorReadOnly(partials, 0);
        try enc.setTensorReadOnly(spec.scratch.sums, 1);
        try enc.setTensorReadOnly(spec.scratch.maxs, 2);
        try enc.setTensorReadOnly(spec.gate_sig, 3);
        try enc.setTensor(spec.out, 4);
        try enc.setValue(qsa.oq4e_attn_graphs.AttnOq4eDenseSdpaCombineParams, &mp, 5);
        try enc.launchThreadgroups(vm.ticket(), .{ 16, rows, 1 }, .{ 1024, 1, 1 });
    }
};

fn recordRow(over_025: *usize, row: harness.GateRow) void {
    const speedup = if (row.new_ns > 0.0) row.old_ns / row.new_ns else 0.0;
    const is_over = row.median_loss > MAX_LOSS_FRAC;
    if (is_over) over_025.* += 1;
    const loss_pct = row.median_loss * 100.0;
    const sign: []const u8 = if (loss_pct >= 0.0) "+" else "";
    std.debug.print(
        "[128-ROW] {s:<28} old={d:8.2}us new={d:8.2}us speedup={d:6.3}x loss={s}{d:.3}% noise={d:5.3}% batch={d:4} verdict={s} le_025={s}\n",
        .{
            row.label,
            row.old_ns / 1000.0,
            row.new_ns / 1000.0,
            speedup,
            sign,
            loss_pct,
            row.noise * 100.0,
            row.batch,
            @tagName(row.verdict),
            if (is_over) "NO" else "YES",
        },
    );
}

const EXPECTED_ROWS: usize = 25;

fn runOneRowCfg(
    smoke_only: bool,
    smoke_count: *usize,
    allocator: std.mem.Allocator,
    gate: *harness.SpeedGate,
    over_025: *usize,
    qs_ctx: *qs.Context,
    label: []const u8,
    ctx: anytype,
    comptime encode_old: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    comptime encode_new: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    parity_outputs: []const harness.ParityBuffer,
    cfg: harness.GateConfig,
) !void {
    if (smoke_only) {
        const Ctx = @TypeOf(ctx);
        const S = struct {
            qs_ctx: *qs.Context,
            inner: Ctx,
            fn runArm(s: *@This(), comptime f: fn (Ctx, *qs.Encoder) anyerror!void) anyerror!void {
                var cb = try s.qs_ctx.beginCommandBuffer(false);
                defer cb.release();
                var enc = try cb.beginCompute();
                try f(s.inner, &enc);
                enc.end();
                _ = try cb.commitAndWait();
            }
            fn runA(s: *@This()) anyerror!void {
                return s.runArm(encode_old);
            }
            fn runB(s: *@This()) anyerror!void {
                return s.runArm(encode_new);
            }
        };
        var s: S = .{ .qs_ctx = qs_ctx, .inner = ctx };
        if (parity_outputs.len > 0) {
            try harness.verifySameBufferParitySubmit(allocator, &s, S.runA, S.runB, parity_outputs, label, .{});
        } else {
            try S.runA(&s);
            try S.runB(&s);
        }
        smoke_count.* += 1;
        std.debug.print("[128-SMOKE] {d:2}/{d} {s} PASS\n", .{ smoke_count.*, EXPECTED_ROWS, label });
        return;
    }
    const row = try harness.runStandardSpeedRow(allocator, gate, qs_ctx, label, ctx, encode_old, encode_new, parity_outputs, cfg);
    recordRow(over_025, row);
}

fn runOneRow(
    smoke_only: bool,
    smoke_count: *usize,
    allocator: std.mem.Allocator,
    gate: *harness.SpeedGate,
    over_025: *usize,
    qs_ctx: *qs.Context,
    label: []const u8,
    ctx: anytype,
    comptime encode_old: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    comptime encode_new: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    parity_outputs: []const harness.ParityBuffer,
) !void {
    return runOneRowCfg(smoke_only, smoke_count, allocator, gate, over_025, qs_ctx, label, ctx, encode_old, encode_new, parity_outputs, .{});
}

fn runAllWinnerRows(allocator: std.mem.Allocator, ctx: *qs.Context, smoke_only: bool) !void {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    var gate: harness.SpeedGate = .{};
    var over_025: usize = 0;
    var smoke_count: usize = 0;
    var lbuf: [64]u8 = undefined;

    // ── Item 1: GDN Linear Verify 128-TG Split-DV (3 rows: TL=2, 4, 8) ──────
    {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const HK: usize = 16;
        const HV: usize = 32;
        const DK: usize = 128;
        const DV: usize = 128;
        const C_DIM: usize = 8192;
        const ROW_DIM: usize = 4096;
        const K_DIM: usize = 2048;

        const qkvz = try arena.allocTensor(&.{ 1, 8, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) }, .bfloat16);
        const x_in = try arena.allocTensor(&.{ 1, 8, @intCast(K_DIM) }, .bfloat16);
        const w_ab = try arena.allocTensor(&.{ @intCast(K_DIM), @intCast(2 * HV) }, .bfloat16);
        const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const conv_in = try arena.allocTensor(&.{ 1, 11, @intCast(C_DIM) }, .bfloat16);
        const state_bf16_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const state_bf16_out = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const q_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const k_sc = try arena.allocTensor(&.{1}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const y_scr = try arena.allocTensor(&.{ 8, @intCast(HV), @intCast(DV) }, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ 8, @intCast(ROW_DIM) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ 1, 8, @intCast(HK), @intCast(DK) }, .float32);
        const pv = try arena.allocTensor(&.{ 1, 8, @intCast(HV), @intCast(DV) }, .float32);
        const pg = try arena.allocTensor(&.{ 1, 8, @intCast(HV), 2 }, .float32);

        fillBf16Rand(qkvz.hostSlice(u16).?, 1001, 0.8);
        fillBf16Rand(x_in.hostSlice(u16).?, 1002, 0.5);
        fillBf16Rand(w_ab.hostSlice(u16).?, 1003, 0.2);
        fillBf16Rand(conv_st.hostSlice(u16).?, 1004, 0.5);
        fillBf16Rand(state_bf16_in.hostSlice(u16).?, 1005, 0.3);
        fillBf16Rand(conv_w.hostSlice(u16).?, 1006, 0.3);
        fillBf16Rand(a_log.hostSlice(u16).?, 1007, 0.5);
        fillBf16Rand(dt_bias.hostSlice(u16).?, 1008, 0.4);
        q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
        fillBf16Rand(norm_w.hostSlice(u16).?, 1009, 0.8);

        for ([_]usize{ 2, 4, 8 }) |tl| {
            const tl_i: i32 = @intCast(tl);
            const qkv_t = viewContig(qkvz, &.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) });
            const x_t = viewContig(x_in, &.{ 1, tl_i, @intCast(K_DIM) });
            const xr_t = viewContig(x_rot, &.{ tl_i, @intCast(ROW_DIM) });
            const y_t = viewContig(y_scr, &.{ tl_i, @intCast(HV), @intCast(DV) });
            const pk_t = viewContig(pk, &.{ 1, tl_i, @intCast(HK), @intCast(DK) });
            const pv_t = viewContig(pv, &.{ 1, tl_i, @intCast(HV), @intCast(DV) });
            const pg_t = viewContig(pg, &.{ 1, tl_i, @intCast(HV), 2 });
            const ci_t = viewContig(conv_in, &.{ 1, 3 + tl_i, @intCast(C_DIM) });
            const C = struct {
                ctx: *qs.Context,
                old_spec: gdn.Verify1DispSpec,
                new_spec: gdn.Verify1DispSplit2DispSpec,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeVerify1Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeVerify1DispSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
                }
            };
            const c: C = .{
                .ctx = ctx,
                .old_spec = .{
                    .qkv = qkv_t, .x_in = x_t, .w_ab = w_ab, .conv_state = conv_st, .state_in = state_bf16_in,
                    .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                    .z_buf = qkv_t, .norm_w = norm_w, .x_rot = xr_t, .pk = pk_t, .pv = pv_t, .pg = pg_t,
                    .conv_in = ci_t, .conv_out = conv_out, .state_out = state_bf16_out, .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                },
                .new_spec = .{
                    .qkv = qkv_t, .x_in = x_t, .w_ab = w_ab, .conv_state = conv_st, .state_in = state_bf16_in,
                    .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                    .z_buf = qkv_t, .norm_w = norm_w, .y_scratch = y_t, .x_rot = xr_t, .pk = pk_t, .pv = pv_t, .pg = pg_t,
                    .conv_in = ci_t, .conv_out = conv_out, .state_out = state_bf16_out, .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                },
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i1_gdn_verify_1disp_TL{d}", .{tl}) catch unreachable;
            const pouts = [_]harness.ParityBuffer{
                .{ .name = "x_rot", .bytes = tensorBytes(xr_t) },
                .{ .name = "state_out", .bytes = tensorBytes(state_bf16_out) },
            };
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 2: GDN BF16 Norm-Gate Strided-Z Joined QKVZ (6 rows) ───────────
    {
        var arena = try ctx.createArena(896 * 1024 * 1024);
        defer arena.deinit();

        const MAX_M: i32 = 16384;
        const qkvz = try arena.allocTensor(&.{ MAX_M, 12288 }, .bfloat16);
        const y_in = try arena.allocTensor(&.{ MAX_M, 32, 128 }, .bfloat16);
        const z_tmp = try arena.allocTensor(&.{ MAX_M, 32, 128 }, .bfloat16);
        const y_out = try arena.allocTensor(&.{ MAX_M, 32, 128 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);

        fillBf16Rand(qkvz.hostSlice(u16).?, 2001, 1.5);
        fillBf16Rand(y_in.hostSlice(u16).?, 2002, 1.2);
        fillBf16Rand(z_tmp.hostSlice(u16).?, 2003, 1.5);
        fillBf16Rand(norm_w.hostSlice(u16).?, 2004, 0.8);

        for ([_]u32{ 1, 8, 64, 512, 4096, 16384 }) |m| {
            const mi: i32 = @intCast(m);
            const qkvz_m = viewContig(qkvz, &.{ mi, 12288 });
            const y_m = viewContig(y_in, &.{ mi, 32, 128 });
            const z_m_2d = viewContig(z_tmp, &.{ mi, 4096 });
            const z_m_3d = viewContig(z_tmp, &.{ mi, 32, 128 });
            const out_m = viewContig(y_out, &.{ mi, 32, 128 });
            const C = struct {
                ctx: *qs.Context,
                m: u32,
                qkvz_m: qs.Tensor,
                y_m: qs.Tensor,
                z_m_2d: qs.Tensor,
                z_m_3d: qs.Tensor,
                norm_w: qs.Tensor,
                out_m: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    try qs.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvz_m, self.z_m_2d, self.m, 3, 2, 1, 4096);
                    enc.memoryBarrierBuffers();
                    _ = try gdn.encodeBf16GdnNormGate(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_in = self.y_m,
                        .z_in = self.z_m_3d,
                        .norm_w = self.norm_w,
                        .y_out = self.out_m,
                        .eps = 1e-6,
                    });
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeBf16GdnNormGateAuto(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_in = self.y_m,
                        .z_buf = self.qkvz_m,
                        .norm_w = self.norm_w,
                        .y_out = self.out_m,
                        .z_off = 8192,
                        .eps = 1e-6,
                    });
                }
            };
            const c: C = .{
                .ctx = ctx, .m = m, .qkvz_m = qkvz_m, .y_m = y_m,
                .z_m_2d = z_m_2d, .z_m_3d = z_m_3d, .norm_w = norm_w, .out_m = out_m,
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i2_gdn_ng_joined_M{d}", .{m}) catch unreachable;
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &.{});
        }
    }

    // ── Item 4: oQ4e Dense SDPA Combine 4-Way D=256 Split (8 rows) ──────────
    {
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const main_psos = try MainSdpaPsos.compile(allocator, ctx);
        const MAX_ROWS: i32 = 8;
        const MAX_KV: i32 = 4096;

        const q_all = try arena.allocTensor(&.{ 1, 16, MAX_ROWS, 256 }, .bfloat16);
        const k_cache = try arena.allocTensor(&.{ 1, 2, MAX_KV, 256 }, .bfloat16);
        const v_cache = try arena.allocTensor(&.{ 1, 2, MAX_KV, 256 }, .bfloat16);
        const gate_all = try arena.allocTensor(&.{ MAX_ROWS, 4096 }, .bfloat16);
        const out_all = try arena.allocTensor(&.{ MAX_ROWS, 4096 }, .bfloat16);
        const maxs = try arena.allocTensor(&.{ MAX_ROWS, 16, 128 }, .float32);
        const sums = try arena.allocTensor(&.{ MAX_ROWS, 16, 128 }, .float32);
        const p1_outs = try arena.allocTensor(&.{ MAX_ROWS, 16, 32, 256 }, .float32);
        const p2_parts = try arena.allocTensor(&.{ MAX_ROWS, 16, 128, 256 }, .bfloat16);

        fillBf16Rand(q_all.hostSlice(u16).?, 4001, 0.5);
        fillBf16Rand(k_cache.hostSlice(u16).?, 4002, 0.5);
        fillBf16Rand(v_cache.hostSlice(u16).?, 4003, 0.5);
        fillBf16Rand(gate_all.hostSlice(u16).?, 4004, 0.8);

        const SdpaCase = struct { plan: u8, rows: u32, n_keys: u32, name: []const u8 };
        const cases = [_]SdpaCase{
            .{ .plan = 1, .rows = 1, .n_keys = 128, .name = "i4_oq4e_sdpa_p1_M1_K128" },
            .{ .plan = 1, .rows = 1, .n_keys = 512, .name = "i4_oq4e_sdpa_p1_M1_K512" },
            .{ .plan = 1, .rows = 4, .n_keys = 512, .name = "i4_oq4e_sdpa_p1_M4_K512" },
            .{ .plan = 1, .rows = 8, .n_keys = 1023, .name = "i4_oq4e_sdpa_p1_M8_K1023" },
            .{ .plan = 2, .rows = 1, .n_keys = 1024, .name = "i4_oq4e_sdpa_p2_M1_K1024" },
            .{ .plan = 2, .rows = 1, .n_keys = 2048, .name = "i4_oq4e_sdpa_p2_M1_K2048" },
            .{ .plan = 2, .rows = 4, .n_keys = 2048, .name = "i4_oq4e_sdpa_p2_M4_K2048" },
            .{ .plan = 2, .rows = 8, .n_keys = 4096, .name = "i4_oq4e_sdpa_p2_M8_K4096" },
        };
        for (cases) |sc| {
            const ri: i32 = @intCast(sc.rows);
            const q_r = viewContig(q_all, &.{ 1, 16, ri, 256 });
            const g_r = viewContig(gate_all, &.{ ri, 4096 });
            const o_r = viewContig(out_all, &.{ ri, 4096 });
            const spec: qsa.oq4e_attn_decode.DenseSdpaGateSpec = .{
                .queries = q_r,
                .kv_k_cache = k_cache,
                .kv_v_cache = v_cache,
                .gate_sig = g_r,
                .out = o_r,
                .n_keys = sc.n_keys,
                .scale = 0.0625,
                .scratch = .{
                    .maxs = maxs,
                    .sums = sums,
                    .p1_outs = if (sc.plan == 1) p1_outs else null,
                    .p2_partials = if (sc.plan == 2) p2_parts else null,
                },
            };
            const C = struct {
                ctx: *qs.Context,
                main_psos: MainSdpaPsos,
                plan: u8,
                spec: qsa.oq4e_attn_decode.DenseSdpaGateSpec,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    if (self.plan == 1) {
                        try self.main_psos.encodeMainPlan1(enc, self.spec);
                    } else {
                        try self.main_psos.encodeMainPlan2(enc, self.spec);
                    }
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try qsa.encodeOq4eDenseSdpaGate(self.ctx.dev, &self.ctx.pipelines, enc, self.spec);
                }
            };
            const c: C = .{ .ctx = ctx, .main_psos = main_psos, .plan = sc.plan, .spec = spec };
            const pouts = [_]harness.ParityBuffer{.{ .name = "out", .bytes = tensorBytes(o_r) }};
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, sc.name, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 5a: Dense-Prefill AttnPrefillQkvPrepBf16 (4 rows) ──────────────
    {
        var arena = try ctx.createArena(384 * 1024 * 1024);
        defer arena.deinit();

        const MAX_M: i32 = 2048;
        const HQ: i32 = 16;
        const HKV: i32 = 2;
        const HD: i32 = 256;
        const qkvi = try arena.allocTensor(&.{ MAX_M, 9856 }, .bfloat16);
        const q_norm = try arena.allocTensor(&.{HD}, .bfloat16);
        const k_norm = try arena.allocTensor(&.{HD}, .bfloat16);
        const q_raw = try arena.allocTensor(&.{ MAX_M, HQ, HD }, .bfloat16);
        const q_nrm = try arena.allocTensor(&.{ MAX_M, HQ, HD }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ MAX_M, HKV, HD }, .bfloat16);
        const k_nrm = try arena.allocTensor(&.{ MAX_M, HKV, HD }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ MAX_M, HKV, HD }, .bfloat16);
        const k_rot = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);
        const v_bhsd = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);
        const oq = try arena.allocTensor(&.{ 1, HQ, MAX_M, HD }, .bfloat16);
        const ok = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);
        const ov = try arena.allocTensor(&.{ 1, HKV, MAX_M, HD }, .bfloat16);

        fillBf16Rand(qkvi.hostSlice(u16).?, 5001, 1.0);
        fillBf16Rand(q_norm.hostSlice(u16).?, 5002, 0.8);
        fillBf16Rand(k_norm.hostSlice(u16).?, 5003, 0.8);

        for ([_]u32{ 64, 256, 1024, 2048 }) |m| {
            const mi: i32 = @intCast(m);
            const qkvi_m = viewContig(qkvi, &.{ mi, 9856 });
            const qr_m = viewContig(q_raw, &.{ mi, HQ, HD });
            const qn_m = viewContig(q_nrm, &.{ mi, HQ, HD });
            const kr_m = viewContig(k_raw, &.{ mi, HKV, HD });
            const kn_m = viewContig(k_nrm, &.{ mi, HKV, HD });
            const vr_m = viewContig(v_raw, &.{ mi, HKV, HD });
            const krot_m = viewContig(k_rot, &.{ 1, HKV, mi, HD });
            const vb_m = viewContig(v_bhsd, &.{ 1, HKV, mi, HD });
            const oq_m = viewContig(oq, &.{ 1, HQ, mi, HD });
            const ok_m = viewContig(ok, &.{ 1, HKV, mi, HD });
            const ov_m = viewContig(ov, &.{ 1, HKV, mi, HD });

            const C = struct {
                ctx: *qs.Context,
                m: u32,
                qkvi_m: qs.Tensor,
                q_norm: qs.Tensor,
                k_norm: qs.Tensor,
                qr_m: qs.Tensor,
                qn_m: qs.Tensor,
                kr_m: qs.Tensor,
                kn_m: qs.Tensor,
                vr_m: qs.Tensor,
                krot_m: qs.Tensor,
                vb_m: qs.Tensor,
                oq_m: qs.Tensor,
                ok_m: qs.Tensor,
                ov_m: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    const mi2: i32 = @intCast(self.m);
                    try qs.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvi_m, viewContig(self.qr_m, &.{ mi2, 4096 }), self.m, 77, 0, 32, 128);
                    try qs.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvi_m, viewContig(self.kr_m, &.{ mi2, 512 }), self.m, 77, 64, 4, 128);
                    try qs.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qkvi_m, viewContig(self.vr_m, &.{ mi2, 512 }), self.m, 77, 68, 4, 128);
                    enc.memoryBarrierBuffers();
                    try qs.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, viewContig(self.qr_m, &.{ mi2 * HQ, HD }), self.q_norm, viewContig(self.qn_m, &.{ mi2 * HQ, HD }), 1e-6, .fast_lossless);
                    try qs.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, viewContig(self.kr_m, &.{ mi2 * HKV, HD }), self.k_norm, viewContig(self.kn_m, &.{ mi2 * HKV, HD }), 1e-6, .fast_lossless);
                    enc.memoryBarrierBuffers();
                    try qs.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.qn_m, mi2, HQ, HD), self.oq_m, 64, false, 10_000_000.0, 1.0, 0, .mlx);
                    try qs.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.kn_m, mi2, HKV, HD), self.krot_m, 64, false, 10_000_000.0, 1.0, 0, .mlx);
                    try qs.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.vr_m, mi2, HKV, HD), self.vb_m);
                    enc.memoryBarrierBuffers();
                    try qs.ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.krot_m, self.vb_m, self.ok_m, self.ov_m, 0);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try qsa.encodeAttnPrefillQkvPrepBf16(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .q_proj = self.qkvi_m,
                        .k_proj = self.qkvi_m,
                        .v_proj = self.qkvi_m,
                        .q_norm = self.q_norm,
                        .k_norm = self.k_norm,
                        .oq = self.oq_m,
                        .ok = self.ok_m,
                        .ov = self.ov_m,
                        .offset = 0,
                        .rope_theta = 10_000_000.0,
                        .eps = 1e-6,
                        .k_col_off = 8192,
                        .v_col_off = 8704,
                        .kv_write_off = 0,
                    });
                }
            };
            const c: C = .{
                .ctx = ctx, .m = m, .qkvi_m = qkvi_m, .q_norm = q_norm, .k_norm = k_norm,
                .qr_m = qr_m, .qn_m = qn_m, .kr_m = kr_m, .kn_m = kn_m, .vr_m = vr_m,
                .krot_m = krot_m, .vb_m = vb_m, .oq_m = oq_m, .ok_m = ok_m, .ov_m = ov_m,
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i5a_qkv_prep_bf16_M{d}", .{m}) catch unreachable;
            const pouts = [_]harness.ParityBuffer{.{ .name = "ov", .bytes = tensorBytes(ov_m) }};
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 5b: DFlash2 Circular-Ring KV Norm+RoPE (4 rows) ────────────────
    {
        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const contig_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
        const ring_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle);

        const CAP: u32 = 2048;
        const HKV: usize = 2;
        const D: usize = 128;

        const kv_all = try arena.allocTensor(&.{ 64, 512 }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        const k_tmp = try arena.allocTensor(&.{ 2, 64, 128 }, .bfloat16);
        const v_tmp = try arena.allocTensor(&.{ 2, 64, 128 }, .bfloat16);
        const k_ring = try arena.allocTensor(&.{ 2, @intCast(CAP), 128 }, .bfloat16);
        const v_ring = try arena.allocTensor(&.{ 2, @intCast(CAP), 128 }, .bfloat16);

        fillBf16Rand(kv_all.hostSlice(u16).?, 5101, 1.0);
        fillBf16Rand(k_norm.hostSlice(u16).?, 5102, 0.8);

        const RingCase = struct { b_len: u32, write_start: u32, wrap_cfg: bool, name: []const u8 };
        const ring_cases = [_]RingCase{
            .{ .b_len = 1, .write_start = 100, .wrap_cfg = false, .name = "i5b_df2_ring_nowrap_B1" },
            .{ .b_len = 3, .write_start = 2046, .wrap_cfg = true, .name = "i5b_df2_ring_wrap_B3" },
            .{ .b_len = 8, .write_start = 2044, .wrap_cfg = true, .name = "i5b_df2_ring_wrap_B8" },
            .{ .b_len = 64, .write_start = 2016, .wrap_cfg = true, .name = "i5b_df2_ring_wrap_B64" },
        };
        const wrap_gate_cfg: harness.GateConfig = .{
            .rounds = 11,
            .min_cb_ns = 8_000_000.0,
            .initial_batch = 512,
            .max_batch = 2048,
            .max_noise_retries = 3,
        };
        for (ring_cases) |rc| {
            const ps = pos_arr.hostSlice(i32).?;
            ps[0] = 4096;
            ps[1] = @intCast(rc.b_len);
            const kv_b = viewContig(kv_all, &.{ @intCast(rc.b_len), 512 });
            const kt_b = viewContig(k_tmp, &.{ 2, @intCast(rc.b_len), 128 });
            const vt_b = viewContig(v_tmp, &.{ 2, @intCast(rc.b_len), 128 });
            const first_len: u32 = @min(rc.b_len, CAP - rc.write_start);
            const wrap_len: u32 = rc.b_len - first_len;

            const C = struct {
                ctx: *qs.Context,
                contig_pso: qs.Pipeline,
                ring_pso: qs.Pipeline,
                b_len: u32,
                write_start: u32,
                first_len: u32,
                wrap_len: u32,
                kv_b: qs.Tensor,
                k_norm: qs.Tensor,
                pos_arr: qs.Tensor,
                kt_b: qs.Tensor,
                vt_b: qs.Tensor,
                k_ring: qs.Tensor,
                v_ring: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    try dflash2.encodeKvNormRopeWithPso(enc, self.contig_pso, .{
                        .b_len = self.b_len,
                        .eps = 1e-6,
                        .rope_theta = 10_000_000.0,
                    }, self.kv_b, self.k_norm, self.pos_arr, self.kt_b, self.vt_b);
                    enc.memoryBarrierBuffers();
                    for (0..HKV) |hi| {
                        const src_hb = hi * @as(usize, self.b_len) * D * 2;
                        const dst_hb = hi * @as(usize, CAP) * D * 2;
                        if (self.first_len > 0) {
                            const fl: i32 = @intCast(self.first_len);
                            const sk1 = viewContig(try self.kt_b.advanceBytes(src_hb), &.{ fl, 128 });
                            const dk1 = viewContig(try self.k_ring.advanceBytes(dst_hb + @as(usize, self.write_start) * D * 2), &.{ fl, 128 });
                            try qs.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sk1, dk1);
                            const sv1 = viewContig(try self.vt_b.advanceBytes(src_hb), &.{ fl, 128 });
                            const dv1 = viewContig(try self.v_ring.advanceBytes(dst_hb + @as(usize, self.write_start) * D * 2), &.{ fl, 128 });
                            try qs.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sv1, dv1);
                        }
                        if (self.wrap_len > 0) {
                            const wl: i32 = @intCast(self.wrap_len);
                            const woff = src_hb + @as(usize, self.first_len) * D * 2;
                            const sk2 = viewContig(try self.kt_b.advanceBytes(woff), &.{ wl, 128 });
                            const dk2 = viewContig(try self.k_ring.advanceBytes(dst_hb), &.{ wl, 128 });
                            try qs.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sk2, dk2);
                            const sv2 = viewContig(try self.vt_b.advanceBytes(woff), &.{ wl, 128 });
                            const dv2 = viewContig(try self.v_ring.advanceBytes(dst_hb), &.{ wl, 128 });
                            try qs.ops.copyStrided(self.ctx.dev, &self.ctx.pipelines, enc, sv2, dv2);
                        }
                    }
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    try dflash2.encodeKvNormRopeRingWithPso(enc, self.ring_pso, .{
                        .b_len = self.b_len,
                        .write_start = self.write_start,
                        .ring_cap = CAP,
                        .eps = 1e-6,
                        .rope_theta = 10_000_000.0,
                    }, self.kv_b, self.k_norm, self.pos_arr, self.k_ring, self.v_ring);
                }
            };
            const c: C = .{
                .ctx = ctx, .contig_pso = contig_pso, .ring_pso = ring_pso,
                .b_len = rc.b_len, .write_start = rc.write_start,
                .first_len = first_len, .wrap_len = wrap_len,
                .kv_b = kv_b, .k_norm = k_norm, .pos_arr = pos_arr,
                .kt_b = kt_b, .vt_b = vt_b, .k_ring = k_ring, .v_ring = v_ring,
            };
            {
                const k_snap = try allocator.alloc(u16, k_ring.hostSlice(u16).?.len);
                defer allocator.free(k_snap);
                const v_snap = try allocator.alloc(u16, v_ring.hostSlice(u16).?.len);
                defer allocator.free(v_snap);
                @memset(k_ring.hostSlice(u16).?, 0xAAAA);
                @memset(v_ring.hostSlice(u16).?, 0xAAAA);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginCompute();
                    try C.runOld(&c, &enc);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                @memcpy(k_snap, k_ring.hostSlice(u16).?);
                @memcpy(v_snap, v_ring.hostSlice(u16).?);
                @memset(k_ring.hostSlice(u16).?, 0x5555);
                @memset(v_ring.hostSlice(u16).?, 0x5555);
                {
                    var cb = try ctx.beginCommandBuffer(false);
                    defer cb.release();
                    var enc = try cb.beginCompute();
                    try C.runNew(&c, &enc);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const kr_got = k_ring.hostSlice(u16).?;
                const vr_got = v_ring.hostSlice(u16).?;
                for (0..HKV) |hi| {
                    for (0..rc.b_len) |t| {
                        const row = (rc.write_start + @as(u32, @intCast(t))) % CAP;
                        const off = (hi * @as(usize, CAP) + @as(usize, row)) * D;
                        try std.testing.expectEqualSlices(u16, k_snap[off .. off + D], kr_got[off .. off + D]);
                        try std.testing.expectEqualSlices(u16, v_snap[off .. off + D], vr_got[off .. off + D]);
                    }
                }
            }
            const cfg = if (rc.wrap_cfg) wrap_gate_cfg else harness.GateConfig{};
            try runOneRowCfg(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, rc.name, &c, C.runOld, C.runNew, &.{}, cfg);
        }
    }

    if (smoke_only) {
        try std.testing.expectEqual(EXPECTED_ROWS, smoke_count);
        std.debug.print("[128-SMOKE-SUMMARY] {d}/{d} PASS\n", .{ smoke_count, EXPECTED_ROWS });
        return;
    }
    std.debug.print("[128-QUARTER-PCT] over_025pct={d}/{d}\n", .{ over_025, EXPECTED_ROWS });
    try gate.finish(EXPECTED_ROWS, "turbonax_128");
    if (over_025 > 0) return error.RegressionOverQuarterPercent;
}

test "gpu-128-speed-gate: smoke_then_full_25_rows" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.UnsupportedOperation;

    // Phase 1: 1-round smoke & same-buffer 0-ULP parity across all 25 winning rows.
    try runAllWinnerRows(allocator, &ctx, true);
    // Phase 2: Full multi-round `-Dmicrobench` speed gate across all 25 winning rows (strict <= 0.25% ceiling).
    try runAllWinnerRows(allocator, &ctx, false);

    try harness.doneSpeedGate();
    speed_done = true;
}
