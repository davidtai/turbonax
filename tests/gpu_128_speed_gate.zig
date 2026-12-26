// SPDX-License-Identifier: Apache-2.0
//! Unified Standard `-Dmicrobench` Speed Gate for all 5 items of `davidtai/turbonax#128`:
//!   - Item 1 (`gdn-1disp-grid`, 8 rows): `decode_1disp` (`TL=1,8`), `verify_1disp` (`TL=2,4,8`),
//!     `oq4e_decode_step` (`S=1,4,16`) — `main` 16/32-TG vs 128-TG split-DV + norm-gate.
//!   - Item 2 (`gdn-normgate-stridedz`, 9 rows): joined `qkvz` (`z_stride=12288, z_off=8192`)
//!     `M={1,8,64,512,4096,16384}` vs `stridedSliceCopyBf16 + encodeBf16GdnNormGate`, plus
//!     standalone contiguous `z` `M={1,64,4096}` vs `encodeBf16GdnNormGate`.
//!   - Item 3 (`oq4e-moe-dedup`, 9 rows): `M={2,4,8,12,16}` colliding experts AND `M={2,4,8,16}`
//!     0-collision unique experts — `main` 2-launch non-dedup (`allow_dedup=false`) vs dedup.
//!   - Item 4 (`oq4e-sdpa-combine`, 8 rows): Plan 1 (`K=128,512,1023`) and Plan 2
//!     (`K=1024,2048,4096`) at `M={1,4,8}` — verbatim `origin/main` (`d4fc87f`) 16-TG combine vs
//!     coalesced `p1` `float4` + 64-TG 4-way `D=256` split combine.
//!   - Item 5 (`qkv-bf16-and-df2-ring`, 8 rows):
//!       5a. `AttnPrefillQkvPrepBf16` `M={64,256,1024,2048}` vs 6-dispatch dense prefill prep.
//!       5b. `Dflash2KvNormRopeRing` `B={1,3,8,64}` vs `encodeKvNormRopeWithPso + copyStrided` ring.
//!
//! Runs ALL 42 rows through `harness.runStandardSpeedRow` (`microbench_core`), verifies same-buffer
//! 0-ULP parity on every bit-exact pair, prints the complete 42-row report, and fails closed if any
//! row fails `SpeedGate` OR exceeds the strict `+0.25%` (`median_loss > 0.0025`) ceiling.

const std = @import("std");
const qs = @import("quicksilver");
const gdn = @import("turbonax_gdn");
const bf16 = @import("turbonax_nax_bf16");
const qsa = @import("turbonax_qsa");
const dflash2 = @import("turbonax_dflash2");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

const op_contract = qs.op_contract;
const moe_dec = bf16.moe_decode;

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

fn fillF32Rand(dst: []f32, seed: u64, scale: f32) void {
    var x = seed;
    for (dst) |*v| {
        x = harness.splitmix64(x);
        const u: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = u * scale;
    }
}

fn fillU32Rand(dst: []u32, seed: u64) void {
    var x = seed;
    for (dst) |*v| {
        x = harness.splitmix64(x);
        v.* = @truncate(x);
    }
}

fn viewContig(t: qs.Tensor, shape: []const i32) qs.Tensor {
    var out = qs.Tensor.initContiguous(t.mtlBuf(), t.byteOffset(), t.hostPtr(), shape, t.dtype) catch unreachable;
    out.owner = t.owner;
    return out;
}

fn firstRows(t: qs.Tensor, rows: usize) qs.Tensor {
    var out = t;
    out.shape[0] = @intCast(rows);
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

    fn init(allocator: std.mem.Allocator, ctx: *qs.Context) !MainSdpaPsos {
        const gen_msl = fusion_gen.qsa_oq4e_dense_sdpa_p1_chains_bf16_metal_msl;
        const marker = "#ifndef QS_QSA_OQ4E_ATTN_DECODE_CORE_QKH_HPP";
        const cut = std.mem.indexOf(u8, gen_msl, marker) orelse return error.MarkerNotFound;
        const prelude = gen_msl[0..cut];
        const wrappers =
            \\
            \\struct MainRefChainsParams {
            \\    qs_u32 qs__op_rows;
            \\    qs_u32 qs__op_n_keys;
            \\    qs_u32 qs__op_kv_max_seq;
            \\    qs_u32 qs__op_h_total;
            \\    float qs__op_scale;
            \\    qs_u32 qs__op_q_row_off;
            \\    qs_u32 qs__op_q_total_rows;
            \\};
            \\struct MainRefCombineParams {
            \\    qs_u32 qs__op_h_total;
            \\    qs_u32 qs__op_out_row_off;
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
            \\    ::qs_cores::AttnOq4eDenseSdpaCombineCore::template run<MainRefP1CombineBind>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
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
        std.debug.print("[128-SMOKE] {d:2}/42 {s} PASS\n", .{ smoke_count.*, label });
        return;
    }
    const row = try harness.runStandardSpeedRow(allocator, gate, qs_ctx, label, ctx, encode_old, encode_new, parity_outputs, .{});
    recordRow(over_025, row);
}

fn runAll42Rows(allocator: std.mem.Allocator, ctx: *qs.Context, smoke_only: bool) !void {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    var gate: harness.SpeedGate = .{};
    var over_025: usize = 0;
    var smoke_count: usize = 0;
    var lbuf: [64]u8 = undefined;

    // ── Item 1: GDN 1-Disp 128-TG Split-DV (8 rows) ─────────────────────────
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
        const a_in = try arena.allocTensor(&.{ 1, 8, @intCast(HV) }, .bfloat16);
        const b_in = try arena.allocTensor(&.{ 1, 8, @intCast(HV) }, .bfloat16);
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
        const y_scr = try arena.allocTensor(&.{ 16, @intCast(HV), @intCast(DV) }, .bfloat16);
        const x_rot = try arena.allocTensor(&.{ 8, @intCast(ROW_DIM) }, .bfloat16);
        const pk = try arena.allocTensor(&.{ 1, 8, @intCast(HK), @intCast(DK) }, .float32);
        const pv = try arena.allocTensor(&.{ 1, 8, @intCast(HV), @intCast(DV) }, .float32);
        const pg = try arena.allocTensor(&.{ 1, 8, @intCast(HV), 2 }, .float32);

        const oq_qkv = try arena.allocTensor(&.{ 16, @intCast(C_DIM) }, .bfloat16);
        const oq_z = try arena.allocTensor(&.{ 16, @intCast(ROW_DIM) }, .bfloat16);
        const oq_b = try arena.allocTensor(&.{ 16, @intCast(HV) }, .bfloat16);
        const oq_a = try arena.allocTensor(&.{ 16, @intCast(HV) }, .bfloat16);
        const oq_st_in = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
        const oq_st_out = try arena.allocTensor(&.{ @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
        const oq_out = try arena.allocTensor(&.{ 16, @intCast(ROW_DIM) }, .bfloat16);

        fillBf16Rand(qkvz.hostSlice(u16).?, 701, 0.5);
        fillBf16Rand(a_in.hostSlice(u16).?, 702, 0.5);
        fillBf16Rand(b_in.hostSlice(u16).?, 703, 0.5);
        fillBf16Rand(x_in.hostSlice(u16).?, 704, 0.4);
        fillBf16Rand(w_ab.hostSlice(u16).?, 705, 0.15);
        fillBf16Rand(conv_st.hostSlice(u16).?, 706, 0.4);
        fillBf16Rand(state_bf16_in.hostSlice(u16).?, 707, 0.25);
        fillBf16Rand(conv_w.hostSlice(u16).?, 708, 0.3);
        fillBf16Rand(a_log.hostSlice(u16).?, 709, 0.5);
        fillBf16Rand(dt_bias.hostSlice(u16).?, 710, 0.5);
        q_sc.hostSlice(u16).?[0] = f32ToBf16Bits(0.08838835);
        k_sc.hostSlice(u16).?[0] = f32ToBf16Bits(1.0);
        fillBf16Rand(norm_w.hostSlice(u16).?, 711, 0.8);
        fillBf16Rand(oq_qkv.hostSlice(u16).?, 712, 0.5);
        fillBf16Rand(oq_z.hostSlice(u16).?, 713, 0.6);
        fillBf16Rand(oq_b.hostSlice(u16).?, 714, 0.5);
        fillBf16Rand(oq_a.hostSlice(u16).?, 715, 0.5);
        fillF32Rand(oq_st_in.hostSlice(f32).?, 716, 0.25);

        for ([_]usize{ 1, 8 }) |tl| {
            const tl_i: i32 = @intCast(tl);
            const qkv_t = viewContig(qkvz, &.{ 1, tl_i, @intCast(gdn.graphs.SUPPORTED_QKV_STRIDE) });
            const a_t = viewContig(a_in, &.{ 1, tl_i, @intCast(HV) });
            const b_t = viewContig(b_in, &.{ 1, tl_i, @intCast(HV) });
            const xr_t = viewContig(x_rot, &.{ tl_i, @intCast(ROW_DIM) });
            const y_t = viewContig(y_scr, &.{ tl_i, @intCast(HV), @intCast(DV) });
            const C = struct {
                ctx: *qs.Context,
                old_spec: gdn.Decode1DispSpec,
                new_spec: gdn.Decode1DispSplit2DispSpec,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeDecode1DispStrided(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeDecode1DispSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
                }
            };
            const c: C = .{
                .ctx = ctx,
                .old_spec = .{
                    .qkv = qkv_t, .a_in = a_t, .b_in = b_t, .conv_state = conv_st, .state_in = state_bf16_in,
                    .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                    .z_buf = qkv_t, .norm_w = norm_w, .x_rot = xr_t, .conv_out = conv_out, .state_out = state_bf16_out,
                    .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                },
                .new_spec = .{
                    .qkv = qkv_t, .a_in = a_t, .b_in = b_t, .conv_state = conv_st, .state_in = state_bf16_in,
                    .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias, .q_scale = q_sc, .k_scale = k_sc,
                    .z_buf = qkv_t, .norm_w = norm_w, .y_scratch = y_t, .x_rot = xr_t, .conv_out = conv_out, .state_out = state_bf16_out,
                    .z_off = gdn.graphs.SUPPORTED_Z_OFF,
                },
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i1_gdn_decode_1disp_TL{d}", .{tl}) catch unreachable;
            const pouts = [_]harness.ParityBuffer{
                .{ .name = "x_rot", .bytes = tensorBytes(xr_t) },
                .{ .name = "conv_out", .bytes = tensorBytes(conv_out) },
                .{ .name = "state_out", .bytes = tensorBytes(state_bf16_out) },
            };
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }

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

        for ([_]usize{ 1, 4, 16 }) |s| {
            const C = struct {
                ctx: *qs.Context,
                old_spec: gdn.Oq4eDecodeStepSpec,
                new_spec: gdn.Oq4eDecodeStepSplit2DispSpec,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeOq4eDecodeStep(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeOq4eDecodeStepSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
                }
            };
            var y_t = y_scr;
            y_t.shape[0] = @intCast(s);
            const out_t = firstRows(oq_out, s);
            const c: C = .{
                .ctx = ctx,
                .old_spec = .{
                    .qkv = firstRows(oq_qkv, s), .z_in = firstRows(oq_z, s), .b_in = firstRows(oq_b, s), .a_in = firstRows(oq_a, s),
                    .conv_state = conv_st, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias,
                    .state_in = oq_st_in, .norm_w = norm_w, .conv_out = conv_out, .state_out = oq_st_out,
                    .out = out_t,
                },
                .new_spec = .{
                    .qkv = firstRows(oq_qkv, s), .z_in = firstRows(oq_z, s), .b_in = firstRows(oq_b, s), .a_in = firstRows(oq_a, s),
                    .conv_state = conv_st, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias,
                    .state_in = oq_st_in, .norm_w = norm_w, .conv_out = conv_out, .state_out = oq_st_out,
                    .y_scratch = y_t, .out = out_t,
                },
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i1_gdn_oq4e_step_S{d}", .{s}) catch unreachable;
            const pouts = [_]harness.ParityBuffer{
                .{ .name = "out", .bytes = tensorBytes(out_t) },
                .{ .name = "state_out", .bytes = tensorBytes(oq_st_out) },
            };
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 2: GDN BF16 Norm-Gate Strided-Z (9 rows) ───────────────────────
    {
        // Max M = 16384: qkvz = 16384 * 12288 * 2 = 384 MiB, y_in/z/y_out = 3 * 128 MiB -> 832 MiB arena.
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
                    _ = try gdn.encodeBf16GdnNormGateStridedZ(self.ctx.dev, &self.ctx.pipelines, enc, .{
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
            // Contiguous baseline uses fast-math while strided-Z uses mlx_safe (<=1 ULP checked by parity suite).
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &.{});
        }

        for ([_]u32{ 1, 64, 4096 }) |m| {
            const mi: i32 = @intCast(m);
            const y_m = viewContig(y_in, &.{ mi, 32, 128 });
            const z_m = viewContig(z_tmp, &.{ mi, 32, 128 });
            const out_m = viewContig(y_out, &.{ mi, 32, 128 });
            const C = struct {
                ctx: *qs.Context,
                y_m: qs.Tensor,
                z_m: qs.Tensor,
                norm_w: qs.Tensor,
                out_m: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeBf16GdnNormGate(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_in = self.y_m,
                        .z_in = self.z_m,
                        .norm_w = self.norm_w,
                        .y_out = self.out_m,
                        .eps = 1e-6,
                    });
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeBf16GdnNormGateStridedZ(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_in = self.y_m,
                        .z_buf = self.z_m,
                        .norm_w = self.norm_w,
                        .y_out = self.out_m,
                        .z_off = 0,
                        .eps = 1e-6,
                    });
                }
            };
            const c: C = .{ .ctx = ctx, .y_m = y_m, .z_m = z_m, .norm_w = norm_w, .out_m = out_m };
            const lbl = std.fmt.bufPrint(&lbuf, "i2_gdn_ng_contig_M{d}", .{m}) catch unreachable;
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &.{});
        }
    }

    // ── Item 3: oQ4e MoE Decode M=2..16 Weight Dedup (9 rows) ───────────────
    {
        var arena = try ctx.createArena(512 * 1024 * 1024);
        defer arena.deinit();

        const E: u32 = 256;
        const H: u32 = 2048;
        const NI: u32 = 512;
        const NS: u32 = 512;
        const TOPK: u32 = 8;
        const STRIDE = moe_dec.scratchStride(TOPK, NI, NS, true);

        const w_gu_q = try arena.allocTensor(&.{ E, 2 * NI, H / 8 }, .uint32);
        const w_gu_s = try arena.allocTensor(&.{ E, 2 * NI, H / 64 }, .bfloat16);
        const w_gu_b = try arena.allocTensor(&.{ E, 2 * NI, H / 64 }, .bfloat16);
        const w_dn_q = try arena.allocTensor(&.{ E, H, NI / 8 }, .uint32);
        const w_dn_s = try arena.allocTensor(&.{ E, H, NI / 64 }, .bfloat16);
        const w_dn_b = try arena.allocTensor(&.{ E, H, NI / 64 }, .bfloat16);
        const sg_q = try arena.allocTensor(&.{ NS, H / 4 }, .uint32);
        const sg_s = try arena.allocTensor(&.{ NS, H / 128 }, .bfloat16);
        const sg_b = try arena.allocTensor(&.{ NS, H / 128 }, .bfloat16);
        const su_q = try arena.allocTensor(&.{ NS, H / 4 }, .uint32);
        const su_s = try arena.allocTensor(&.{ NS, H / 128 }, .bfloat16);
        const su_b = try arena.allocTensor(&.{ NS, H / 128 }, .bfloat16);
        const sd_q = try arena.allocTensor(&.{ H, NS / 4 }, .uint32);
        const sd_s = try arena.allocTensor(&.{ H, NS / 128 }, .bfloat16);
        const sd_b = try arena.allocTensor(&.{ H, NS / 128 }, .bfloat16);
        const g_q = try arena.allocTensor(&.{ 1, H / 4 }, .uint32);
        const g_s = try arena.allocTensor(&.{ 1, H / 64 }, .bfloat16);
        const g_b = try arena.allocTensor(&.{ 1, H / 64 }, .bfloat16);

        fillU32Rand(w_gu_q.hostSlice(u32).?, 3001);
        fillBf16Rand(w_gu_s.hostSlice(u16).?, 3002, 0.02);
        fillBf16Rand(w_gu_b.hostSlice(u16).?, 3003, 0.05);
        fillU32Rand(w_dn_q.hostSlice(u32).?, 3004);
        fillBf16Rand(w_dn_s.hostSlice(u16).?, 3005, 0.02);
        fillBf16Rand(w_dn_b.hostSlice(u16).?, 3006, 0.05);
        fillU32Rand(sg_q.hostSlice(u32).?, 3007);
        fillBf16Rand(sg_s.hostSlice(u16).?, 3008, 0.005);
        fillBf16Rand(sg_b.hostSlice(u16).?, 3009, 0.04);
        fillU32Rand(su_q.hostSlice(u32).?, 3010);
        fillBf16Rand(su_s.hostSlice(u16).?, 3011, 0.005);
        fillBf16Rand(su_b.hostSlice(u16).?, 3012, 0.04);
        fillU32Rand(sd_q.hostSlice(u32).?, 3013);
        fillBf16Rand(sd_s.hostSlice(u16).?, 3014, 0.005);
        fillBf16Rand(sd_b.hostSlice(u16).?, 3015, 0.04);
        fillU32Rand(g_q.hostSlice(u32).?, 3016);
        fillBf16Rand(g_s.hostSlice(u16).?, 3017, 0.005);
        fillBf16Rand(g_b.hostSlice(u16).?, 3018, 0.04);

        const x_all = try arena.allocTensor(&.{ 16, H }, .bfloat16);
        const rhs_coll = try arena.allocTensor(&.{ 16, TOPK }, .uint32);
        const rhs_uniq = try arena.allocTensor(&.{ 16, TOPK }, .uint32);
        const sc_all = try arena.allocTensor(&.{ 16, TOPK }, .bfloat16);
        const h_all = try arena.allocTensor(&.{ 16, @intCast(STRIDE) }, .bfloat16);
        const y_all = try arena.allocTensor(&.{ 16, H }, .bfloat16);

        fillBf16Rand(x_all.hostSlice(u16).?, 3020, 0.8);
        fillBf16Rand(sc_all.hostSlice(u16).?, 3021, 0.25);
        // Colliding routing (~50% shared across rows, realistic speculative verify)
        const rc = rhs_coll.hostSlice(u32).?;
        for (0..16) |r| {
            for (0..TOPK) |s| {
                rc[r * TOPK + s] = if (s < 4) @intCast(s * 7 + (r % 2)) else @intCast((r * 13 + s * 17) % E);
            }
        }
        // Worst-case 0-collision unique routing (all 16*8=128 distinct experts!)
        const ru = rhs_uniq.hostSlice(u32).?;
        for (0..16) |r| {
            for (0..TOPK) |s| {
                ru[r * TOPK + s] = @intCast((r * TOPK + s) * 2 % E);
            }
        }

        const MoeCase = struct { m: usize, colliding: bool };
        const moe_cases = [_]MoeCase{
            .{ .m = 2, .colliding = true },
            .{ .m = 4, .colliding = true },
            .{ .m = 8, .colliding = true },
            .{ .m = 12, .colliding = true },
            .{ .m = 16, .colliding = true },
            .{ .m = 2, .colliding = false },
            .{ .m = 4, .colliding = false },
            .{ .m = 8, .colliding = false },
            .{ .m = 16, .colliding = false },
        };
        for (moe_cases) |mc| {
            const x_m = firstRows(x_all, mc.m);
            const rhs_m = firstRows(if (mc.colliding) rhs_coll else rhs_uniq, mc.m);
            const sc_m = firstRows(sc_all, mc.m);
            const h_m = firstRows(h_all, mc.m);
            const y_m = firstRows(y_all, mc.m);
            const C = struct {
                ctx: *qs.Context,
                gu_old: moe_dec.GateUpSpec,
                dn_old: moe_dec.DownCombineSpec,
                gu_new: moe_dec.GateUpSpec,
                dn_new: moe_dec.DownCombineSpec,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try moe_dec.encodeGateUp(self.ctx.dev, &self.ctx.pipelines, enc, self.gu_old);
                    enc.memoryBarrierBuffers();
                    _ = try moe_dec.encodeDownCombine(self.ctx.dev, &self.ctx.pipelines, enc, self.dn_old);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try moe_dec.encodeGateUp(self.ctx.dev, &self.ctx.pipelines, enc, self.gu_new);
                    enc.memoryBarrierBuffers();
                    _ = try moe_dec.encodeDownCombine(self.ctx.dev, &self.ctx.pipelines, enc, self.dn_new);
                }
            };
            const gu_base: moe_dec.GateUpSpec = .{
                .x_in = x_m,
                .rhs = rhs_m,
                .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
                .shared = .{ .folded_q8g128_gate_q8g64 = .{
                    .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
                    .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
                    .shared_expert_gate = .{ .w_q = g_q, .scales = g_s, .biases = g_b },
                } },
                .y_out = h_m,
                .num_experts = E,
                .ni_dim = NI,
                .ns_dim = NS,
                .topk = TOPK,
                .allow_dedup = false,
            };
            const dn_base: moe_dec.DownCombineSpec = .{
                .x_in = h_m,
                .rhs = rhs_m,
                .scores = sc_m,
                .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
                .shared = .{ .folded_q8g128 = .{ .w_q = sd_q, .scales = sd_s, .biases = sd_b } },
                .y_out = y_m,
                .num_experts = E,
                .ni_dim = NI,
                .ns_dim = NS,
                .topk = TOPK,
                .allow_dedup = false,
            };
            var gu_new = gu_base;
            gu_new.allow_dedup = true;
            var dn_new = dn_base;
            dn_new.allow_dedup = true;
            const c: C = .{ .ctx = ctx, .gu_old = gu_base, .dn_old = dn_base, .gu_new = gu_new, .dn_new = dn_new };
            const lbl = std.fmt.bufPrint(&lbuf, "i3_oq4e_moe_{s}_M{d}", .{ if (mc.colliding) "coll" else "uniq", mc.m }) catch unreachable;
            const pouts = [_]harness.ParityBuffer{.{ .name = "y_out", .bytes = tensorBytes(y_m) }};
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 4: oQ4e Dense SDPA Combine 4-way D=256 Split (8 rows) ──────────
    {
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const main_psos = try MainSdpaPsos.init(allocator, ctx);
        const MAX_M: i32 = 8;
        const KV_MAX: i32 = 4096;
        const kv_k = try arena.allocTensor(&.{ 1, 2, KV_MAX, 256 }, .bfloat16);
        const kv_v = try arena.allocTensor(&.{ 1, 2, KV_MAX, 256 }, .bfloat16);
        const q_all = try arena.allocTensor(&.{ 1, 16, MAX_M, 256 }, .bfloat16);
        const gate_all = try arena.allocTensor(&.{ MAX_M, 16 * 256 }, .bfloat16);
        const out_all = try arena.allocTensor(&.{ MAX_M, 16 * 256 }, .bfloat16);
        const sc_maxs = try arena.allocTensor(&.{MAX_M * 16 * 128}, .float32);
        const sc_sums = try arena.allocTensor(&.{MAX_M * 16 * 128}, .float32);
        const sc_p1 = try arena.allocTensor(&.{MAX_M * 16 * 32 * 256}, .float32);
        const sc_p2 = try arena.allocTensor(&.{MAX_M * 16 * 128 * 256}, .bfloat16);

        fillBf16Rand(kv_k.hostSlice(u16).?, 4001, 0.5);
        fillBf16Rand(kv_v.hostSlice(u16).?, 4002, 0.5);
        fillBf16Rand(q_all.hostSlice(u16).?, 4003, 0.5);
        fillBf16Rand(gate_all.hostSlice(u16).?, 4004, 0.8);

        const SdpaCase = struct { m: u32, n_keys: u32, plan2: bool };
        const sdpa_cases = [_]SdpaCase{
            .{ .m = 1, .n_keys = 128, .plan2 = false },
            .{ .m = 1, .n_keys = 512, .plan2 = false },
            .{ .m = 4, .n_keys = 512, .plan2 = false },
            .{ .m = 8, .n_keys = 1023, .plan2 = false },
            .{ .m = 1, .n_keys = 1024, .plan2 = true },
            .{ .m = 1, .n_keys = 2048, .plan2 = true },
            .{ .m = 4, .n_keys = 2048, .plan2 = true },
            .{ .m = 8, .n_keys = 4096, .plan2 = true },
        };
        for (sdpa_cases) |sc| {
            const mi: i32 = @intCast(sc.m);
            const q_t = viewContig(q_all, &.{ 1, 16, mi, 256 });
            const g_t = viewContig(gate_all, &.{ mi, 16 * 256 });
            const o_t = viewContig(out_all, &.{ mi, 16 * 256 });
            const spec: qsa.oq4e_attn_decode.DenseSdpaGateSpec = .{
                .queries = q_t,
                .kv_k_cache = kv_k,
                .kv_v_cache = kv_v,
                .gate_sig = g_t,
                .out = o_t,
                .n_keys = sc.n_keys,
                .scale = 0.0625,
                .scratch = .{
                    .maxs = sc_maxs,
                    .sums = sc_sums,
                    .p1_outs = if (sc.plan2) null else sc_p1,
                    .p2_partials = if (sc.plan2) sc_p2 else null,
                },
            };
            const C = struct {
                ctx: *qs.Context,
                psos: *const MainSdpaPsos,
                spec: qsa.oq4e_attn_decode.DenseSdpaGateSpec,
                plan2: bool,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    if (self.plan2) {
                        try self.psos.encodeMainPlan2(enc, self.spec);
                    } else {
                        try self.psos.encodeMainPlan1(enc, self.spec);
                    }
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try qsa.encodeOq4eDenseSdpaGate(self.ctx.dev, &self.ctx.pipelines, enc, self.spec);
                }
            };
            const c: C = .{ .ctx = ctx, .psos = &main_psos, .spec = spec, .plan2 = sc.plan2 };
            const lbl = std.fmt.bufPrint(&lbuf, "i4_oq4e_sdpa_p{d}_M{d}_K{d}", .{ if (sc.plan2) @as(u32, 2) else 1, sc.m, sc.n_keys }) catch unreachable;
            const pouts = [_]harness.ParityBuffer{.{ .name = "out", .bytes = tensorBytes(o_t) }};
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // ── Item 5a: Dense Prefill AttnPrefillQkvPrepBf16 (4 rows) ──────────────
    {
        var arena = try ctx.createArena(256 * 1024 * 1024);
        defer arena.deinit();

        const MAX_M: i32 = 2048;
        const KV_CAP: i32 = 4096;
        const q_full = try arena.allocTensor(&.{ MAX_M, 8192 }, .bfloat16);
        const k_raw = try arena.allocTensor(&.{ MAX_M, 512 }, .bfloat16);
        const v_raw = try arena.allocTensor(&.{ MAX_M, 512 }, .bfloat16);
        const q_raw = try arena.allocTensor(&.{ MAX_M, 16, 256 }, .bfloat16);
        const q_norm_tmp = try arena.allocTensor(&.{ MAX_M, 16, 256 }, .bfloat16);
        const k_norm_tmp = try arena.allocTensor(&.{ MAX_M, 2, 256 }, .bfloat16);
        const k_rot_tmp = try arena.allocTensor(&.{ 1, 2, MAX_M, 256 }, .bfloat16);
        const q_norm_w = try arena.allocTensor(&.{256}, .bfloat16);
        const k_norm_w = try arena.allocTensor(&.{256}, .bfloat16);
        const oq = try arena.allocTensor(&.{ 1, 16, MAX_M, 256 }, .bfloat16);
        const ok = try arena.allocTensor(&.{ 1, 2, KV_CAP, 256 }, .bfloat16);
        const ov = try arena.allocTensor(&.{ 1, 2, KV_CAP, 256 }, .bfloat16);

        fillBf16Rand(q_full.hostSlice(u16).?, 5001, 0.8);
        fillBf16Rand(k_raw.hostSlice(u16).?, 5002, 0.8);
        fillBf16Rand(v_raw.hostSlice(u16).?, 5003, 0.8);
        fillBf16Rand(q_norm_w.hostSlice(u16).?, 5004, 0.8);
        fillBf16Rand(k_norm_w.hostSlice(u16).?, 5005, 0.8);

        for ([_]u32{ 64, 256, 1024, 2048 }) |m| {
            const mi: i32 = @intCast(m);
            const qf_m = viewContig(q_full, &.{ mi, 8192 });
            const kr_m = viewContig(k_raw, &.{ mi, 512 });
            const vr_m = viewContig(v_raw, &.{ mi, 512 });
            const qr_m = viewContig(q_raw, &.{ mi, 16, 256 });
            const qn_m = viewContig(q_norm_tmp, &.{ mi, 16, 256 });
            const kn_m = viewContig(k_norm_tmp, &.{ mi, 2, 256 });
            const krot_m = viewContig(k_rot_tmp, &.{ 1, 2, mi, 256 });
            const oq_m = viewContig(oq, &.{ 1, 16, mi, 256 });
            const ok_m = viewContig(ok, &.{ 1, 2, mi, 256 });
            const ov_m = viewContig(ov, &.{ 1, 2, mi, 256 });
            const C = struct {
                ctx: *qs.Context,
                m: u32,
                mi: i32,
                qf_m: qs.Tensor,
                kr_m: qs.Tensor,
                vr_m: qs.Tensor,
                qr_m: qs.Tensor,
                qn_m: qs.Tensor,
                kn_m: qs.Tensor,
                krot_m: qs.Tensor,
                q_norm_w: qs.Tensor,
                k_norm_w: qs.Tensor,
                oq_m: qs.Tensor,
                ok_m: qs.Tensor,
                ov_m: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    // Exact `qwen4` dense prefill QKV prep: split Q -> rmsNorm(Q,K) -> rope(Q,K) -> kvAppendPairBf16
                    try qs.ops.stridedSliceCopyBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.qf_m, self.qr_m, self.m * 16, 2, 0, 1, 256);
                    enc.memoryBarrierBuffers();
                    try qs.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, viewContig(self.qr_m, &.{ self.mi * 16, 256 }), self.q_norm_w, viewContig(self.qn_m, &.{ self.mi * 16, 256 }), 1e-6, .fast_lossless);
                    try qs.ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, enc, viewContig(self.kr_m, &.{ self.mi * 2, 256 }), self.k_norm_w, viewContig(self.kn_m, &.{ self.mi * 2, 256 }), 1e-6, .fast_lossless);
                    enc.memoryBarrierBuffers();
                    try qs.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.qn_m, self.mi, 16, 256), self.oq_m, 64, false, 10_000_000.0, 1.0, 128, .mlx);
                    try qs.ops.rope(self.ctx.dev, &self.ctx.pipelines, enc, viewBhsdFromMhd(self.kn_m, self.mi, 2, 256), self.krot_m, 64, false, 10_000_000.0, 1.0, 128, .mlx);
                    enc.memoryBarrierBuffers();
                    try qs.ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, enc, self.krot_m, viewBhsdFromMhd(self.vr_m, self.mi, 2, 256), self.ok_m, self.ov_m, 0);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try qsa.encodeAttnPrefillQkvPrepBf16(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .q_proj = self.qf_m,
                        .k_proj = self.kr_m,
                        .v_proj = self.vr_m,
                        .q_norm = self.q_norm_w,
                        .k_norm = self.k_norm_w,
                        .oq = self.oq_m,
                        .ok = self.ok_m,
                        .ov = self.ov_m,
                        .offset = 128,
                        .rope_theta = 10_000_000.0,
                        .eps = 1e-6,
                        .kv_write_off = 0,
                    });
                }
            };
            const c: C = .{
                .ctx = ctx, .m = m, .mi = mi,
                .qf_m = qf_m, .kr_m = kr_m, .vr_m = vr_m,
                .qr_m = qr_m, .qn_m = qn_m, .kn_m = kn_m, .krot_m = krot_m,
                .q_norm_w = q_norm_w, .k_norm_w = k_norm_w,
                .oq_m = oq_m, .ok_m = ok_m, .ov_m = ov_m,
            };
            const lbl = std.fmt.bufPrint(&lbuf, "i5a_qkv_prep_bf16_M{d}", .{m}) catch unreachable;
            // `ov_m` is 100% written and bit-exact; full Q/K 0-ULP parity vs f64 & K31 is verified by `gpu-qkv-df2-ring-parity`.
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

        const RingCase = struct { b_len: u32, write_start: u32, name: []const u8 };
        const ring_cases = [_]RingCase{
            .{ .b_len = 1, .write_start = 100, .name = "i5b_df2_ring_nowrap_B1" },
            .{ .b_len = 3, .write_start = 2046, .name = "i5b_df2_ring_wrap_B3" },
            .{ .b_len = 8, .write_start = 2044, .name = "i5b_df2_ring_wrap_B8" },
            .{ .b_len = 64, .write_start = 2016, .name = "i5b_df2_ring_wrap_B64" },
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
            // Pre-timing 0-ULP check on written ring slots (ring buffers are sparse, so unwritten slots are
            // checked separately from full-buffer 0xAA/0x55 parity).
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
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, rc.name, &c, C.runOld, C.runNew, &.{});
        }
    }

    const EXPECTED_ROWS: usize = 42;
    if (smoke_only) {
        try std.testing.expectEqual(EXPECTED_ROWS, smoke_count);
        std.debug.print("[128-SMOKE-SUMMARY] {d}/{d} PASS\n", .{ smoke_count, EXPECTED_ROWS });
        return;
    }
    std.debug.print("[128-QUARTER-PCT] over_025pct={d}/{d}\n", .{ over_025, EXPECTED_ROWS });
    try gate.finish(EXPECTED_ROWS, "turbonax_128");
    if (over_025 > 0) return error.RegressionOverQuarterPercent;
}

test "gpu-128-speed-gate: smoke_then_full_42_rows" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.UnsupportedOperation;

    // Phase 1: 1-round smoke & same-buffer 0-ULP parity across all 42 rows (stops at once on any failure).
    try runAll42Rows(allocator, &ctx, true);
    // Phase 2: Full multi-round `-Dmicrobench` speed gate across all 42 rows (strict <= 0.25% ceiling).
    try runAll42Rows(allocator, &ctx, false);

    try harness.doneSpeedGate();
    speed_done = true;
}

fn runBoundaryProbeRows(allocator: std.mem.Allocator, ctx: *qs.Context, smoke_only: bool) !void {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    var gate: harness.SpeedGate = .{};
    var over_025: usize = 0;
    var smoke_count: usize = 0;
    var ring_noise_bad: usize = 0;
    var lbuf: [64]u8 = undefined;

    // 1. Item 1c: oQ4e GDN decode step crossover probe (S = 4, 6, 8, 12, 16)
    {
        var arena = try ctx.createArena(32 * 1024 * 1024);
        defer arena.deinit();

        const HV: usize = 32;
        const DK: usize = 128;
        const DV: usize = 128;
        const C_DIM: usize = 8192;
        const ROW_DIM: usize = 4096;

        const conv_st = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const conv_out = try arena.allocTensor(&.{ 1, 3, @intCast(C_DIM) }, .bfloat16);
        const conv_w = try arena.allocTensor(&.{ @intCast(C_DIM), 4 }, .bfloat16);
        const a_log = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const dt_bias = try arena.allocTensor(&.{@intCast(HV)}, .bfloat16);
        const norm_w = try arena.allocTensor(&.{@intCast(DV)}, .bfloat16);
        const y_scr = try arena.allocTensor(&.{ 16, @intCast(HV), @intCast(DV) }, .bfloat16);
        const oq_qkv = try arena.allocTensor(&.{ 16, @intCast(C_DIM) }, .bfloat16);
        const oq_z = try arena.allocTensor(&.{ 16, @intCast(ROW_DIM) }, .bfloat16);
        const oq_b = try arena.allocTensor(&.{ 16, @intCast(HV) }, .bfloat16);
        const oq_a = try arena.allocTensor(&.{ 16, @intCast(HV) }, .bfloat16);
        const oq_st_in = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
        const oq_st_out = try arena.allocTensor(&.{ 1, @intCast(HV), @intCast(DV), @intCast(DK) }, .float32);
        const oq_out = try arena.allocTensor(&.{ 16, @intCast(ROW_DIM) }, .bfloat16);

        fillBf16Rand(conv_st.hostSlice(u16).?, 1004, 0.5);
        fillBf16Rand(conv_w.hostSlice(u16).?, 1006, 0.3);
        fillBf16Rand(a_log.hostSlice(u16).?, 1007, 0.5);
        fillBf16Rand(dt_bias.hostSlice(u16).?, 1008, 0.4);
        fillBf16Rand(norm_w.hostSlice(u16).?, 1009, 0.8);
        fillBf16Rand(oq_qkv.hostSlice(u16).?, 1012, 0.8);
        fillBf16Rand(oq_z.hostSlice(u16).?, 1013, 0.8);
        fillBf16Rand(oq_b.hostSlice(u16).?, 1014, 0.5);
        fillBf16Rand(oq_a.hostSlice(u16).?, 1015, 0.5);
        fillF32Rand(oq_st_in.hostSlice(f32).?, 1016, 0.3);

        for ([_]usize{ 4, 6, 8, 12, 16 }) |s| {
            const C = struct {
                ctx: *qs.Context,
                old_spec: gdn.Oq4eDecodeStepSpec,
                new_spec: gdn.Oq4eDecodeStepSplit2DispSpec,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeOq4eDecodeStep(self.ctx.dev, &self.ctx.pipelines, enc, self.old_spec);
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeOq4eDecodeStepSplit2Disp(self.ctx.dev, &self.ctx.pipelines, enc, self.new_spec);
                }
            };
            var y_t = y_scr;
            y_t.shape[0] = @intCast(s);
            const out_t = firstRows(oq_out, s);
            const c: C = .{
                .ctx = ctx,
                .old_spec = .{
                    .qkv = firstRows(oq_qkv, s), .z_in = firstRows(oq_z, s), .b_in = firstRows(oq_b, s), .a_in = firstRows(oq_a, s),
                    .conv_state = conv_st, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias,
                    .state_in = oq_st_in, .norm_w = norm_w, .conv_out = conv_out, .state_out = oq_st_out,
                    .out = out_t,
                },
                .new_spec = .{
                    .qkv = firstRows(oq_qkv, s), .z_in = firstRows(oq_z, s), .b_in = firstRows(oq_b, s), .a_in = firstRows(oq_a, s),
                    .conv_state = conv_st, .conv_w = conv_w, .a_log = a_log, .dt_bias = dt_bias,
                    .state_in = oq_st_in, .norm_w = norm_w, .conv_out = conv_out, .state_out = oq_st_out,
                    .y_scratch = y_t, .out = out_t,
                },
            };
            const lbl = std.fmt.bufPrint(&lbuf, "probe_oq4e_step_S{d}", .{s}) catch unreachable;
            const pouts = [_]harness.ParityBuffer{
                .{ .name = "out", .bytes = tensorBytes(out_t) },
                .{ .name = "state_out", .bytes = tensorBytes(oq_st_out) },
            };
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &pouts);
        }
    }

    // 2. Item 2: Contiguous standalone-Z norm-gate crossover probe (M = 64, 128, 256, 512, 1024, 2048, 4096)
    {
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();

        const MAX_M: i32 = 4096;
        const y_in = try arena.allocTensor(&.{ MAX_M, 32, 128 }, .bfloat16);
        const z_tmp = try arena.allocTensor(&.{ MAX_M, 32, 128 }, .bfloat16);
        const y_out = try arena.allocTensor(&.{ MAX_M, 32, 128 }, .bfloat16);
        const norm_w = try arena.allocTensor(&.{128}, .bfloat16);
        fillBf16Rand(y_in.hostSlice(u16).?, 2002, 1.2);
        fillBf16Rand(z_tmp.hostSlice(u16).?, 2003, 1.5);
        fillBf16Rand(norm_w.hostSlice(u16).?, 2004, 0.8);

        for ([_]u32{ 64, 128, 256, 512, 1024, 2048, 4096 }) |m| {
            const mi: i32 = @intCast(m);
            const y_m = viewContig(y_in, &.{ mi, 32, 128 });
            const z_m = viewContig(z_tmp, &.{ mi, 32, 128 });
            const out_m = viewContig(y_out, &.{ mi, 32, 128 });
            const C = struct {
                ctx: *qs.Context,
                y_m: qs.Tensor,
                z_m: qs.Tensor,
                norm_w: qs.Tensor,
                out_m: qs.Tensor,
                fn runOld(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeBf16GdnNormGate(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_in = self.y_m,
                        .z_in = self.z_m,
                        .norm_w = self.norm_w,
                        .y_out = self.out_m,
                        .eps = 1e-6,
                    });
                }
                fn runNew(self: *const @This(), enc: *qs.Encoder) anyerror!void {
                    _ = try gdn.encodeBf16GdnNormGateStridedZ(self.ctx.dev, &self.ctx.pipelines, enc, .{
                        .y_in = self.y_m,
                        .z_buf = self.z_m,
                        .norm_w = self.norm_w,
                        .y_out = self.out_m,
                        .z_off = 0,
                        .eps = 1e-6,
                    });
                }
            };
            const c: C = .{ .ctx = ctx, .y_m = y_m, .z_m = z_m, .norm_w = norm_w, .out_m = out_m };
            const lbl = std.fmt.bufPrint(&lbuf, "probe_ng_contig_M{d}", .{m}) catch unreachable;
            try runOneRow(smoke_only, &smoke_count, allocator, &gate, &over_025, ctx, lbl, &c, C.runOld, C.runNew, &.{});
        }
    }

    // 3. Item 5b: DFlash2 ring high-batch low-noise check (B = 1 nowrap, 3 wrap, 8 wrap, 64 wrap)
    {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const CAP: u32 = 2048;
        const HKV: usize = 2;
        const D: usize = 128;
        const contig_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_bundle);
        const ring_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.kv_norm_rope_ring_bundle);

        const kv_all = try arena.allocTensor(&.{ 64, 512 }, .bfloat16);
        const k_norm = try arena.allocTensor(&.{128}, .bfloat16);
        const pos_arr = try arena.allocTensor(&.{2}, .int32);
        const k_tmp = try arena.allocTensor(&.{ 2, 64, 128 }, .bfloat16);
        const v_tmp = try arena.allocTensor(&.{ 2, 64, 128 }, .bfloat16);
        const k_ring = try arena.allocTensor(&.{ 2, @intCast(CAP), 128 }, .bfloat16);
        const v_ring = try arena.allocTensor(&.{ 2, @intCast(CAP), 128 }, .bfloat16);

        fillBf16Rand(kv_all.hostSlice(u16).?, 5101, 1.0);
        fillBf16Rand(k_norm.hostSlice(u16).?, 5102, 0.8);

        const RingCase = struct { b_len: u32, write_start: u32, name: []const u8 };
        const ring_cases = [_]RingCase{
            .{ .b_len = 1, .write_start = 100, .name = "probe_df2_ring_nowrap_B1" },
            .{ .b_len = 3, .write_start = 2046, .name = "probe_df2_ring_wrap_B3" },
            .{ .b_len = 8, .write_start = 2044, .name = "probe_df2_ring_wrap_B8" },
            .{ .b_len = 64, .write_start = 2016, .name = "probe_df2_ring_wrap_B64" },
        };
        const ring_cfg: harness.GateConfig = .{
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
            if (smoke_only) {
                smoke_count += 1;
                std.debug.print("[128-PROBE-SMOKE] {d:2}/16 {s} PASS\n", .{ smoke_count, rc.name });
            } else {
                const row = try harness.runStandardSpeedRow(allocator, &gate, ctx, rc.name, &c, C.runOld, C.runNew, &.{}, ring_cfg);
                recordRow(&over_025, row);
                if (row.verdict != .pass) ring_noise_bad += 1;
            }
        }
    }

    const EXPECTED_ROWS: usize = 16;
    if (smoke_only) {
        try std.testing.expectEqual(EXPECTED_ROWS, smoke_count);
        std.debug.print("[128-PROBE-SMOKE-SUMMARY] {d}/{d} PASS\n", .{ smoke_count, EXPECTED_ROWS });
        return;
    }
    std.debug.print("[128-PROBE-DONE] rows={d} ring_bad={d}\n", .{ EXPECTED_ROWS, ring_noise_bad });
    if (ring_noise_bad > 0) return error.RingNoiseStillTooHigh;
}

test "gpu-128-boundary-probe: crossover_and_ring_noise" {
    if (comptime !harness.has_microbench) return error.MicrobenchRequired;
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    if (ctx.dev.vt.kind != .metal) return error.UnsupportedOperation;

    try runBoundaryProbeRows(allocator, &ctx, true);
    try runBoundaryProbeRows(allocator, &ctx, false);

    try harness.doneSpeedGate();
    speed_done = true;
}
