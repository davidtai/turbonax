// SPDX-License-Identifier: Apache-2.0
//! Fail-closed runtime dispatch for BF16 Split-KV Lane Decode/Verify Attention
//! (`partial`, `tail`, `merge`, `D=256`, `CK=512`, `TK=64`, chain and verify-tree).

const std = @import("std");
const qs = @import("quicksilver");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");
const common = @import("common.zig");

const op_contract = qs.op_contract;
const Route = common.Route;

pub const D: u32 = 256;
pub const CK: u32 = 512;
pub const TK: u32 = 64;
pub const MAX_ROWS: u32 = 16; // Matches v1 `row_attn.MAX_ROWS` (`src/attention/lane_attn.zig:21`).
pub const TILES_PER_GROUP: u32 = 16;
pub const TAIL_SG: u32 = 4;

comptime {
    @setEvalBranchQuota(2_000_000);
    const want_tsg = std.fmt.comptimePrint("QS_STATIC_CONSTEXPR int kTSG = {d};", .{TAIL_SG});
    if (std.mem.indexOf(u8, gen.attn_lane_tail_d256_bf16_metal_msl, want_tsg) == null)
        @compileError("lane_attn.TAIL_SG does not match AttnLaneTailLoaderD256::kTSG in generated MSL");
    const want_ck = std.fmt.comptimePrint("QS_STATIC_CONSTEXPR int kCK = {d};", .{CK});
    if (std.mem.indexOf(u8, gen.attn_lane_tail_d256_bf16_metal_msl, want_ck) == null)
        @compileError("lane_attn.CK does not match AttnLaneTailLoaderD256::kCK in generated MSL");
    if (std.mem.indexOf(u8, gen.attn_lane_merge_d256_bf16_metal_msl, want_ck) == null)
        @compileError("lane_attn.CK does not match AttnLaneMergeD256Loader::kCK in generated MSL");
}

pub const LanePlan = struct {
    hkv: u32,
    gqa: u32,
    w: u32,
    p: u32,
    pt: u32,
    ca: u32,
    ncb: u32,
    sga: u32,
    rp: u32,
    sg: u32,
    maxd: u32,

    pub fn init(h: u32, hkv: u32, w: u32, total_keys: u32, max_depth: u32) op_contract.Error!LanePlan {
        if (h == 0 or hkv == 0 or (h % hkv) != 0 or w == 0 or w > MAX_ROWS or total_keys < w) return error.InvalidShape;
        const gqa = h / hkv;
        if (gqa > 16) return error.InvalidShape;
        const p = total_keys - w;
        const pt = (p / TK) * TK;
        const ca = (pt + CK - 1) / CK;
        const ncb = ((p + max_depth) / CK) - (pt / CK) + 1;
        const sga = common.ceilDivPos(gqa * w, 16);
        const rp = 16 * sga;
        const sg = @min(sga, TILES_PER_GROUP);
        return .{
            .hkv = hkv,
            .gqa = gqa,
            .w = w,
            .p = p,
            .pt = pt,
            .ca = ca,
            .ncb = ncb,
            .sga = sga,
            .rp = rp,
            .sg = sg,
            .maxd = max_depth + 1,
        };
    }

    /// Re-derives the plan from `(hkv, gqa, w, p, maxd)` and refuses any tampered or out-of-range fields.
    pub fn verify(self: LanePlan) op_contract.Error!void {
        if (self.maxd == 0) return error.InvalidShape;
        const h = std.math.mul(u32, self.hkv, self.gqa) catch return error.InvalidShape;
        const total_keys = std.math.add(u32, self.p, self.w) catch return error.InvalidShape;
        const expected = try LanePlan.init(h, self.hkv, self.w, total_keys, self.maxd - 1);
        if (!std.meta.eql(self, expected)) return error.InvalidShape;
    }
};

const ANY_RANK = op_contract.Rank.range(1, 4);

// ── 1. Partial ──

pub const LanePartialMeta = struct {
    plan: LanePlan,
    scale: f32,
    k_sh: i64,
    k_ss: i64,
    v_sh: i64,
    v_ss: i64,
};

pub const LanePartialBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
};

pub const LanePartialArg = enum(u8) { q = 0, k = 1, v = 2, po = 3, pm = 4, pl = 5 };

fn validateLanePartial(
    facts: *const op_contract.Facts(LanePartialArg),
    meta: LanePartialMeta,
) op_contract.Error!op_contract.Need(LanePartialArg, void) {
    try meta.plan.verify();
    if (meta.plan.ca == 0 or meta.plan.pt == 0 or meta.plan.sg == 0) return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    try common.checkStridedBuffer4(kf, .{ 1, meta.plan.hkv, meta.plan.pt, D }, .{ 0, meta.k_sh, meta.k_ss, 1 });
    try common.checkStridedBuffer4(vf, .{ 1, meta.plan.hkv, meta.plan.pt, D }, .{ 0, meta.v_sh, meta.v_ss, 1 });
    const partial_rows = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, meta.plan.ca), meta.plan.rp);
    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, meta.plan.gqa), meta.plan.w), D);
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, meta.plan.pt), D);
    return .{
        .dims = {},
        .elems = .init(.{
            .q = q_elems,
            .k = kv_elems,
            .v = kv_elems,
            .po = try op_contract.checkedMulU64(partial_rows, D),
            .pm = partial_rows,
            .pl = partial_rows,
        }),
    };
}

pub const LANE_PARTIAL_CONTRACT: op_contract.OpContract(LanePartialArg, Route, LanePartialMeta, void) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .po = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pm = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pl = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{gen.attn_lane_partial_d256_bf16_metal_fn} }),
    .dims = validateLanePartial,
};

pub fn encodeLanePartial(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: LanePartialBuffers,
    meta: LanePartialMeta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(LanePartialArg) = .init(.{
        .q = bufs.q.facts(), .k = bufs.k.facts(), .v = bufs.v.facts(),
        .po = bufs.po.facts(), .pm = bufs.pm.facts(), .pl = bufs.pl.facts(),
    });
    const v = try op_contract.validate(&LANE_PARTIAL_CONTRACT, .metal, &facts, meta);
    const compiled = try common.compileAndValidatePipeline(
        dev,
        cache,
        .{ .fn_name_z = gen.attn_lane_partial_d256_bf16_metal_fn, .msl_source = gen.attn_lane_partial_d256_bf16_metal_msl, .math_mode = gen.attn_lane_partial_d256_bf16_metal_math_mode },
        true,
        .{ .required_tg_threads = meta.plan.sg * 32, .required_simdgroups = meta.plan.sg },
    );
    const p: graphs.AttnLanePartialParams = .{
        .scale = meta.scale,
        .L = @intCast(meta.plan.pt),
        .nch = @intCast(meta.plan.ca),
        .nq = @intCast(meta.plan.w),
        .sga = @intCast(meta.plan.sga),
        .gqa = @intCast(meta.plan.gqa),
        .sg = @intCast(meta.plan.sg),
        .k_sh_lo = common.packI64Lo(meta.k_sh),
        .k_sh_hi = common.packI64Hi(meta.k_sh),
        .k_ss_lo = common.packI64Lo(meta.k_ss),
        .k_ss_hi = common.packI64Hi(meta.k_ss),
        .v_sh_lo = common.packI64Lo(meta.v_sh),
        .v_sh_hi = common.packI64Hi(meta.v_sh),
        .v_ss_lo = common.packI64Lo(meta.v_ss),
        .v_ss_hi = common.packI64Hi(meta.v_ss),
    };
    const grid = [3]u32{ meta.plan.hkv, meta.plan.ca, common.ceilDivPos(meta.plan.sga, meta.plan.sg) };
    const tg = [3]u32{ meta.plan.sg * 32, 1, 1 };
    const root = graphs.graph_attn_lane_partial_d256_bf16.single;
    const ticket = v.ticket();
    try common.bindPipeline(enc, ticket, compiled);
    try enc.setTensorReadOnly(bufs.q, comptime common.bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime common.bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime common.bufSlot(root, "v"));
    try enc.setTensor(bufs.po, comptime common.bufSlot(root, "po"));
    try enc.setTensor(bufs.pm, comptime common.bufSlot(root, "pm"));
    try enc.setTensor(bufs.pl, comptime common.bufSlot(root, "pl"));
    try enc.setValue(graphs.AttnLanePartialParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. Tail ──

pub const LaneTailMeta = struct {
    plan: LanePlan,
    scale: f32,
    k_sh: i64,
    k_ss: i64,
    v_sh: i64,
    v_ss: i64,
};

pub const LaneTailBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    paths: qs.Tensor,
    depths: qs.Tensor,
    poa: qs.Tensor,
    pma: qs.Tensor,
    pla: qs.Tensor,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
};

pub const LaneTailArg = enum(u8) { q = 0, k = 1, v = 2, paths = 3, depths = 4, poa = 5, pma = 6, pla = 7, po = 8, pm = 9, pl = 10 };

fn validateLaneTail(
    facts: *const op_contract.Facts(LaneTailArg),
    meta: LaneTailMeta,
) op_contract.Error!op_contract.Need(LaneTailArg, void) {
    try meta.plan.verify();
    if (meta.plan.ncb == 0 or meta.plan.maxd == 0) return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const total_keys = meta.plan.p + meta.plan.w;
    try common.checkStridedBuffer4(kf, .{ 1, meta.plan.hkv, total_keys, D }, .{ 0, meta.k_sh, meta.k_ss, 1 });
    try common.checkStridedBuffer4(vf, .{ 1, meta.plan.hkv, total_keys, D }, .{ 0, meta.v_sh, meta.v_ss, 1 });
    const nb = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, meta.plan.ncb), meta.plan.w), 16);
    const has_prefix = meta.plan.ca > 0 and meta.plan.pt > (meta.plan.pt / CK) * CK;
    const pa_rows = if (has_prefix) try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, meta.plan.ca), meta.plan.rp) else 1;
    return .{
        .dims = {},
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, meta.plan.gqa), meta.plan.w), D),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, total_keys), D),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(meta.plan.hkv, total_keys), D),
            .paths = try op_contract.checkedMulU64(meta.plan.w, meta.plan.maxd),
            .depths = meta.plan.w,
            .poa = if (has_prefix) try op_contract.checkedMulU64(pa_rows, D) else 1,
            .pma = pa_rows,
            .pla = pa_rows,
            .po = try op_contract.checkedMulU64(nb, D),
            .pm = nb,
            .pl = nb,
        }),
    };
}

pub const LANE_TAIL_CONTRACT: op_contract.OpContract(LaneTailArg, Route, LaneTailMeta, void) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .paths = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .depths = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .poa = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .po = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pm = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pl = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{gen.attn_lane_tail_d256_bf16_metal_fn} }),
    .dims = validateLaneTail,
};

pub fn encodeLaneTail(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: LaneTailBuffers,
    meta: LaneTailMeta,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(LaneTailArg) = .init(.{
        .q = bufs.q.facts(), .k = bufs.k.facts(), .v = bufs.v.facts(),
        .paths = bufs.paths.facts(), .depths = bufs.depths.facts(),
        .poa = bufs.poa.facts(), .pma = bufs.pma.facts(), .pla = bufs.pla.facts(),
        .po = bufs.po.facts(), .pm = bufs.pm.facts(), .pl = bufs.pl.facts(),
    });
    const v = try op_contract.validate(&LANE_TAIL_CONTRACT, .metal, &facts, meta);
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(meta.plan.gqa));
    try fc.putInt32(1, @intCast(meta.plan.maxd));
    const compiled = try common.compileAndValidatePipelineFc(
        dev,
        cache,
        .{ .fn_name_z = gen.attn_lane_tail_d256_bf16_metal_fn, .msl_source = gen.attn_lane_tail_d256_bf16_metal_msl, .math_mode = gen.attn_lane_tail_d256_bf16_metal_math_mode },
        true,
        .{ .required_tg_threads = TAIL_SG * 32, .required_simdgroups = TAIL_SG },
        &fc,
    );
    const p: graphs.AttnLaneTailParams = .{
        .scale = meta.scale,
        .P = @intCast(meta.plan.p),
        .PT = @intCast(meta.plan.pt),
        .W = @intCast(meta.plan.w),
        .ncb = @intCast(meta.plan.ncb),
        .ca = @intCast(@max(meta.plan.ca, 1)),
        .rpa = @intCast(meta.plan.rp),
        .k_sh_lo = common.packI64Lo(meta.k_sh),
        .k_sh_hi = common.packI64Hi(meta.k_sh),
        .k_ss_lo = common.packI64Lo(meta.k_ss),
        .k_ss_hi = common.packI64Hi(meta.k_ss),
        .v_sh_lo = common.packI64Lo(meta.v_sh),
        .v_sh_hi = common.packI64Hi(meta.v_sh),
        .v_ss_lo = common.packI64Lo(meta.v_ss),
        .v_ss_hi = common.packI64Hi(meta.v_ss),
    };
    const grid = [3]u32{ meta.plan.hkv, meta.plan.ncb, meta.plan.w };
    const tg = [3]u32{ TAIL_SG * 32, 1, 1 };
    const root = graphs.graph_attn_lane_tail_d256_bf16.single;
    const ticket = v.ticket();
    try common.bindPipelineFc(enc, ticket, compiled, &fc);
    try enc.setTensorReadOnly(bufs.q, comptime common.bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime common.bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime common.bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.paths, comptime common.bufSlot(root, "paths"));
    try enc.setTensorReadOnly(bufs.depths, comptime common.bufSlot(root, "depths"));
    try enc.setTensorReadOnly(bufs.poa, comptime common.bufSlot(root, "poa"));
    try enc.setTensorReadOnly(bufs.pma, comptime common.bufSlot(root, "pma"));
    try enc.setTensorReadOnly(bufs.pla, comptime common.bufSlot(root, "pla"));
    try enc.setTensor(bufs.po, comptime common.bufSlot(root, "po"));
    try enc.setTensor(bufs.pm, comptime common.bufSlot(root, "pm"));
    try enc.setTensor(bufs.pl, comptime common.bufSlot(root, "pl"));
    try enc.setValue(graphs.AttnLaneTailParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. Merge ──

pub const LaneMergeBuffers = struct {
    poa: qs.Tensor,
    pma: qs.Tensor,
    pla: qs.Tensor,
    pob: qs.Tensor,
    pmb: qs.Tensor,
    plb: qs.Tensor,
    out: qs.Tensor,
};

pub const LaneMergeArg = enum(u8) { poa = 0, pma = 1, pla = 2, pob = 3, pmb = 4, plb = 5, out = 6 };

fn validateLaneMerge(
    facts: *const op_contract.Facts(LaneMergeArg),
    plan: LanePlan,
) op_contract.Error!op_contract.Need(LaneMergeArg, void) {
    try plan.verify();
    const poa_f = facts.get(.poa) orelse return error.InvalidShape;
    const pob_f = facts.get(.pob) orelse return error.InvalidShape;
    const out_f = facts.get(.out) orelse return error.InvalidShape;
    // AttnLaneMergeBf16Core accesses poa/pob as float4 and out as 16-byte ulong2.
    if ((poa_f.byte_offset % 16) != 0 or (pob_f.byte_offset % 16) != 0 or (out_f.byte_offset % 16) != 0) {
        return error.InvalidShape;
    }
    const ct = plan.pt / CK;
    const pa_rows = if (ct > 0) try op_contract.checkedMulU64(try op_contract.checkedMulU64(plan.hkv, @max(plan.ca, 1)), plan.rp) else 1;
    const pb_rows = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(plan.hkv, plan.ncb), plan.w), 16);
    const out_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(try op_contract.checkedMulU64(plan.hkv, plan.gqa), plan.w), D);
    return .{
        .dims = {},
        .elems = .init(.{
            .poa = if (ct > 0) try op_contract.checkedMulU64(pa_rows, D) else 1,
            .pma = pa_rows,
            .pla = pa_rows,
            .pob = try op_contract.checkedMulU64(pb_rows, D),
            .pmb = pb_rows,
            .plb = pb_rows,
            .out = out_elems,
        }),
    };
}

pub const LANE_MERGE_CONTRACT: op_contract.OpContract(LaneMergeArg, Route, LanePlan, void) = .{
    .args = .init(.{
        .poa = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pob = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .pmb = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .plb = .{ .role = .buffer_ro, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = ANY_RANK, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{gen.attn_lane_merge_d256_bf16_metal_fn} }),
    .dims = validateLaneMerge,
};

pub fn encodeLaneMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: LaneMergeBuffers,
    plan: LanePlan,
) common.DispatchError!common.DispatchResult {
    const facts: op_contract.Facts(LaneMergeArg) = .init(.{
        .poa = bufs.poa.facts(), .pma = bufs.pma.facts(), .pla = bufs.pla.facts(),
        .pob = bufs.pob.facts(), .pmb = bufs.pmb.facts(), .plb = bufs.plb.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &facts, plan);
    var fc: qs.FnConstants = .{};
    try fc.putInt32(0, @intCast(plan.gqa));
    const compiled = try common.compileAndValidatePipelineFc(
        dev,
        cache,
        .{ .fn_name_z = gen.attn_lane_merge_d256_bf16_metal_fn, .msl_source = gen.attn_lane_merge_d256_bf16_metal_msl, .math_mode = gen.attn_lane_merge_d256_bf16_metal_math_mode },
        false,
        .{ .required_tg_threads = 32, .required_simdgroups = 1 },
        &fc,
    );
    const p: graphs.AttnLaneMergeParams = .{
        .w = @intCast(plan.w),
        .pt = @intCast(plan.pt),
        .ncb = @intCast(plan.ncb),
        .ca = @intCast(@max(plan.ca, 1)),
        .rpa = @intCast(plan.rp),
    };
    const grid = [3]u32{ plan.hkv, plan.w * plan.gqa, 1 };
    const tg = [3]u32{ 32, 1, 1 };
    const root = graphs.graph_attn_lane_merge_d256_bf16.single;
    const ticket = v.ticket();
    try common.bindPipelineFc(enc, ticket, compiled, &fc);
    try enc.setTensorReadOnly(bufs.poa, comptime common.bufSlot(root, "poa"));
    try enc.setTensorReadOnly(bufs.pma, comptime common.bufSlot(root, "pma"));
    try enc.setTensorReadOnly(bufs.pla, comptime common.bufSlot(root, "pla"));
    try enc.setTensorReadOnly(bufs.pob, comptime common.bufSlot(root, "pob"));
    try enc.setTensorReadOnly(bufs.pmb, comptime common.bufSlot(root, "pmb"));
    try enc.setTensorReadOnly(bufs.plb, comptime common.bufSlot(root, "plb"));
    try enc.setTensor(bufs.out, comptime common.bufSlot(root, "out"));
    try enc.setValue(graphs.AttnLaneMergeParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub fn allServedBundles() []const qs.KernelBundle {
    return &.{
        .{ .fn_name_z = gen.attn_lane_partial_d256_bf16_metal_fn, .msl_source = gen.attn_lane_partial_d256_bf16_metal_msl, .math_mode = gen.attn_lane_partial_d256_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_lane_tail_d256_bf16_metal_fn, .msl_source = gen.attn_lane_tail_d256_bf16_metal_msl, .math_mode = gen.attn_lane_tail_d256_bf16_metal_math_mode },
        .{ .fn_name_z = gen.attn_lane_merge_d256_bf16_metal_fn, .msl_source = gen.attn_lane_merge_d256_bf16_metal_msl, .math_mode = gen.attn_lane_merge_d256_bf16_metal_math_mode },
    };
}

test "attn/lane_attn: LanePlan geometry and negative rejection" {
    const plan = try LanePlan.init(24, 4, 16, 1100, 15);
    try std.testing.expectEqual(@as(u32, 1084), plan.p);
    try std.testing.expectEqual(@as(u32, 1024), plan.pt);
    try std.testing.expectEqual(@as(u32, 2), plan.ca);
    try std.testing.expectEqual(@as(u32, 1), plan.ncb);
    try std.testing.expectEqual(@as(u32, 6), plan.sga);
    try std.testing.expectEqual(@as(u32, 96), plan.rp);
    try std.testing.expectError(error.InvalidShape, LanePlan.init(34, 2, 1, 100, 0));
    try std.testing.expectError(error.InvalidShape, LanePlan.init(24, 4, 16, 10, 15));
    try std.testing.expectError(error.InvalidShape, LanePlan.init(24, 4, MAX_ROWS + 1, 100, 16));

    // Validators must reject hand-built / tampered LanePlan and OOB KV strides.
    const mfacts: op_contract.Facts(LaneMergeArg) = .init(.{
        .poa = common.makeFakeFacts(&.{1 << 22}, .float32, 1),
        .pma = common.makeFakeFacts(&.{1 << 22}, .float32, 2),
        .pla = common.makeFakeFacts(&.{1 << 22}, .float32, 3),
        .pob = common.makeFakeFacts(&.{1 << 22}, .float32, 4),
        .pmb = common.makeFakeFacts(&.{1 << 22}, .float32, 5),
        .plb = common.makeFakeFacts(&.{1 << 22}, .float32, 6),
        .out = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 7),
    });
    _ = try op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &mfacts, plan);
    var bad_gqa = plan;
    bad_gqa.gqa = 24;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &mfacts, bad_gqa));
    var bad_rp = plan;
    bad_rp.rp = 16;
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &mfacts, bad_rp));

    // AttnLaneMergeBf16Core vector loads/stores require 16-byte aligned base offsets on poa, pob, out.
    var bad_out_off = mfacts;
    var out_off_f = mfacts.get(.out).?;
    out_off_f.byte_offset = 8;
    bad_out_off.set(.out, out_off_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &bad_out_off, plan));

    var bad_poa_off = mfacts;
    var poa_off_f = mfacts.get(.poa).?;
    poa_off_f.byte_offset = 4;
    bad_poa_off.set(.poa, poa_off_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &bad_poa_off, plan));

    var bad_pob_off = mfacts;
    var pob_off_f = mfacts.get(.pob).?;
    pob_off_f.byte_offset = 4;
    bad_pob_off.set(.pob, pob_off_f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &bad_pob_off, plan));

    var aligned_off = mfacts;
    poa_off_f.byte_offset = 16;
    pob_off_f.byte_offset = 16;
    out_off_f.byte_offset = 16;
    aligned_off.set(.poa, poa_off_f);
    aligned_off.set(.pob, pob_off_f);
    aligned_off.set(.out, out_off_f);
    _ = try op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &aligned_off, plan);

    // 2^32 output elements MUST be rejected by op_contract Step 4 before 32-bit lane_merge indexing.
    const huge_plan = try LanePlan.init(4096 * 16, 4096, 16, 4096, 15);
    const huge_mfacts: op_contract.Facts(LaneMergeArg) = .init(.{
        .poa = common.makeFakeFacts(&.{ 1 << 20, 4096 }, .float32, 1),
        .pma = common.makeFakeFacts(&.{1 << 24}, .float32, 2),
        .pla = common.makeFakeFacts(&.{1 << 24}, .float32, 3),
        .pob = common.makeFakeFacts(&.{ 1 << 20, 256 }, .float32, 4),
        .pmb = common.makeFakeFacts(&.{1 << 20}, .float32, 5),
        .plb = common.makeFakeFacts(&.{1 << 20}, .float32, 6),
        .out = common.makeFakeFacts(&.{ 4096 * 16, 16, 256 }, .bfloat16, 7),
    });
    try std.testing.expectError(error.ElementLimitExceeded, op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &huge_mfacts, huge_plan));

    const pfacts: op_contract.Facts(LanePartialArg) = .init(.{
        .q = common.makeFakeFacts(&.{1 << 22}, .bfloat16, 1),
        .k = common.makeFakeFacts(&.{ 1, 4, 1024, 256 }, .bfloat16, 2),
        .v = common.makeFakeFacts(&.{ 1, 4, 1024, 256 }, .bfloat16, 3),
        .po = common.makeFakeFacts(&.{1 << 22}, .float32, 4),
        .pm = common.makeFakeFacts(&.{1 << 22}, .float32, 5),
        .pl = common.makeFakeFacts(&.{1 << 22}, .float32, 6),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&LANE_PARTIAL_CONTRACT, .metal, &pfacts, .{
        .plan = plan, .scale = 0.0625, .k_sh = 2048 * 256, .k_ss = 256, .v_sh = 1024 * 256, .v_ss = 256,
    }));
}
