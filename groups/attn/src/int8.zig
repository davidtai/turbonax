// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Fast 8-bit attention graphs (`turbonax-attn` INT8 lane).
//!
//! Covers all 4 Fast 8-bit graphs:
//! - NAX Q8 prefill attention (`nax_prefill_int8_dk256_wn2`, DK=DV=256, WM=4, WN=2)
//! - NAX Q8 per-tile / mean-smoothed quantizer (`nax_attn_q8_quant`)
//! - QSA sparse block scorer INT8 (`qsa_score_int8`)
//! - Per-row 128-wide INT8 index quantizer (`int8_row_quant`)
//!
//! Design invariants:
//! - Zero default field values on all public descriptor, option, plan, and contract structs.
//! - Zero hidden GPU allocations: every quantized scratch, output, and cfg tensor is caller-owned.
//! - Every dispatch is CBC `op_contract` validated with exact generated kernel authorization.
//! - Buffer and parameter slots are derived at comptime from `quickgroup_fusion`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const NaxPrefillCfg = graphs.NaxPrefillCfg;
pub const NaxAttnQ8QuantParams = graphs.NaxAttnQ8QuantParams;
pub const QsaScoreParams = graphs.QsaScoreParams;
pub const Int8RowQuantParams = graphs.Int8RowQuantParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;
pub const NAX_Q8_DK: u32 = 256;
pub const NAX_Q8_DV: u32 = 256;
pub const NAX_Q8_WM: u32 = 4;
pub const NAX_Q8_WN: u32 = 2;
pub const NAX_Q8_BQ: u32 = NAX_Q8_WM * 16;
pub const NAX_Q8_BK: u32 = 32;
pub const NAX_Q8_NSG: u32 = NAX_Q8_WM * NAX_Q8_WN;
pub const QSA_IDX_DIM: u32 = 128;

pub const GraphId = enum(u8) {
    nax_prefill_int8_dk256_wn2,
    nax_prefill_int8_dk256_wn2_gen,
    nax_attn_q8_quant,
    qsa_score_int8,
    int8_row_quant,
};

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const CompiledPipeline = struct {
    pso: qs.Pipeline,
    metrics: PsoMetrics,
};

pub const DispatchResult = struct {
    graph_id: GraphId,
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const DispatchError = qs.Error || OccupancyError;

pub const Route = enum(u8) {
    metal = 0,
};

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

fn checkedStrideI32(s: i64) op_contract.Error!i32 {
    if (s < std.math.minInt(i32) or s > std.math.maxInt(i32)) return error.InvalidShape;
    return @intCast(s);
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown attn int8 buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) @compileError("graph elides params binding: " ++ root.id());
        break :blk abi.params_buffer_index;
    };
}

pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .nax_prefill_int8_dk256_wn2 => .{
            .fn_name_z = fusion_gen.nax_prefill_int8_dk256_wn2_metal_fn,
            .msl_source = fusion_gen.nax_prefill_int8_dk256_wn2_metal_msl,
            .math_mode = fusion_gen.nax_prefill_int8_dk256_wn2_metal_math_mode,
        },
        .nax_prefill_int8_dk256_wn2_gen => .{
            .fn_name_z = fusion_gen.nax_prefill_int8_dk256_wn2_gen_metal_fn,
            .msl_source = fusion_gen.nax_prefill_int8_dk256_wn2_gen_metal_msl,
            .math_mode = fusion_gen.nax_prefill_int8_dk256_wn2_gen_metal_math_mode,
        },
        .nax_attn_q8_quant => .{
            .fn_name_z = fusion_gen.nax_attn_q8_quant_metal_fn,
            .msl_source = fusion_gen.nax_attn_q8_quant_metal_msl,
            .math_mode = fusion_gen.nax_attn_q8_quant_metal_math_mode,
        },
        .qsa_score_int8 => .{
            .fn_name_z = fusion_gen.qsa_score_int8_metal_fn,
            .msl_source = fusion_gen.qsa_score_int8_metal_msl,
            .math_mode = fusion_gen.qsa_score_int8_metal_math_mode,
        },
        .int8_row_quant => .{
            .fn_name_z = fusion_gen.int8_row_quant_metal_fn,
            .msl_source = fusion_gen.int8_row_quant_metal_msl,
            .math_mode = fusion_gen.int8_row_quant_metal_math_mode,
        },
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (contract.required_tg_threads == 0 or contract.required_simdgroups == 0) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.thread_execution_width == 0) return error.OccupancyFloorFailed;
    if ((contract.required_tg_threads % metrics.thread_execution_width) != 0) {
        return error.OccupancyFloorFailed;
    }
    if ((contract.required_tg_threads / metrics.thread_execution_width) != contract.required_simdgroups) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.static_tg_memory_bytes > contract.max_static_tg_sram_bytes) {
        return error.ThreadgroupSramExceeded;
    }
}

pub fn psoMetrics(pso: qs.Pipeline) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = 0,
    };
}

pub fn compileAndValidatePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    graph_id: GraphId,
    require_nax: bool,
    occupancy: OccupancyContract,
) (qs.Error || OccupancyError)!CompiledPipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (require_nax and !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, kernelBundle(graph_id));
    const metrics = psoMetrics(pso);
    try validatePsoOccupancy(metrics, occupancy);
    return .{ .pso = pso, .metrics = metrics };
}

// ── 1. NAX Prefill INT8 DK=256 WN=2 ──────────────────────────────────────────

pub const NaxPrefillQ8Options = struct {
    scale: f32,
    window: u32,
    causal: bool,
    has_sinks: bool,
    first_pass: bool,
    last_pass: bool,
    kb_begin: u32,
    kb_end: u32,
};

pub const NaxPrefillQ8Buffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    sinks: qs.Tensor,
    state_in: qs.Tensor,
    cfg: qs.Tensor,
    qi: qs.Tensor,
    ki: qs.Tensor,
    qs: qs.Tensor,
    ks: qs.Tensor,
    out: qs.Tensor,
    state_out: qs.Tensor,
};

pub const NaxPrefillQ8Plan = struct {
    graph_id: GraphId,
    grid: [3]u32,
    tg: [3]u32,
    cfg: NaxPrefillCfg,
};

pub const NaxPrefillQ8Arg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    sinks = 3,
    state_in = 4,
    cfg = 5,
    qi = 6,
    ki = 7,
    qs = 8,
    ks = 9,
    out = 10,
    state_out = 11,
};

pub const NaxPrefillQ8Dims = struct {
    b: u32,
    h: u32,
    hkv: u32,
    q_len: u32,
    k_len: u32,
    nq: u32,
    nk: u32,
};

/// Build the 28-word device `cfg` descriptor for `NaxPrefillAttnCore` (INT8 DK=DV=256, WM=4, WN=2).
pub fn packNaxPrefillQ8Cfg(
    q_facts: op_contract.ArgFacts,
    k_facts: op_contract.ArgFacts,
    v_facts: op_contract.ArgFacts,
    opts: NaxPrefillQ8Options,
) op_contract.Error!NaxPrefillCfg {
    if (q_facts.ndim != 4 or k_facts.ndim != 4 or v_facts.ndim != 4) return error.InvalidShape;
    const b = try op_contract.checkedPosDimU32(q_facts.shape[0]);
    const h = try op_contract.checkedPosDimU32(q_facts.shape[1]);
    const q_len = try op_contract.checkedPosDimU32(q_facts.shape[2]);
    const dk = try op_contract.checkedPosDimU32(q_facts.shape[3]);
    const kb = try op_contract.checkedPosDimU32(k_facts.shape[0]);
    const hkv = try op_contract.checkedPosDimU32(k_facts.shape[1]);
    const k_len = try op_contract.checkedPosDimU32(k_facts.shape[2]);
    const k_dk = try op_contract.checkedPosDimU32(k_facts.shape[3]);
    const vb = try op_contract.checkedPosDimU32(v_facts.shape[0]);
    const v_hkv = try op_contract.checkedPosDimU32(v_facts.shape[1]);
    const v_kl = try op_contract.checkedPosDimU32(v_facts.shape[2]);
    const dv = try op_contract.checkedPosDimU32(v_facts.shape[3]);

    if (kb != b or vb != b or v_hkv != hkv or v_kl != k_len) return error.InvalidShape;
    if (dk != NAX_Q8_DK or k_dk != NAX_Q8_DK or dv != NAX_Q8_DV) return error.InvalidShape;
    if ((h % hkv) != 0 or k_len < q_len) return error.InvalidShape;
    if (q_facts.strides[3] != 1 or k_facts.strides[3] != 1 or v_facts.strides[3] != 1) return error.InvalidShape;

    const nq = ceilDivPos(q_len, NAX_Q8_BQ);
    const nk = ceilDivPos(k_len, NAX_Q8_BK);
    const nq_aligned = q_len / NAX_Q8_BQ;
    const nk_aligned = k_len / NAX_Q8_BK;
    if (opts.kb_begin > opts.kb_end or opts.kb_end > nk) return error.InvalidShape;

    var flags: u32 = 0;
    if (opts.causal) flags |= NaxPrefillCfg.FLAG_CAUSAL;
    if (opts.has_sinks) flags |= NaxPrefillCfg.FLAG_HAS_SINKS;
    if (opts.first_pass) flags |= NaxPrefillCfg.FLAG_FIRST_PASS;
    if (opts.last_pass) flags |= NaxPrefillCfg.FLAG_LAST_PASS;
    if ((q_len % NAX_Q8_BQ) == 0) flags |= NaxPrefillCfg.FLAG_ALIGN_Q;
    if ((k_len % NAX_Q8_BK) == 0) flags |= NaxPrefillCfg.FLAG_ALIGN_K;

    const scale_u32: u32 = @bitCast(opts.scale);
    return .{
        .b = @intCast(b),
        .h = @intCast(h),
        .d = @intCast(NAX_Q8_DK),
        .q_len = @intCast(q_len),
        .k_len = @intCast(k_len),
        .gqa_factor = @intCast(h / hkv),
        .scale_bits = @bitCast(scale_u32),
        .nq = @intCast(nq),
        .nk = @intCast(nk),
        .nq_aligned = @intCast(nq_aligned),
        .nk_aligned = @intCast(nk_aligned),
        .q_len_rem = @intCast(q_len - nq_aligned * NAX_Q8_BQ),
        .k_len_rem = @intCast(k_len - nk_aligned * NAX_Q8_BK),
        .q_len_off = @intCast(k_len - q_len),
        .kb_begin = @intCast(opts.kb_begin),
        .kb_end = @intCast(opts.kb_end),
        .window = @intCast(opts.window),
        .flags = @bitCast(flags),
        .pad = 0,
        .q_s0 = try checkedStrideI32(q_facts.strides[0]),
        .q_s1 = try checkedStrideI32(q_facts.strides[1]),
        .q_s2 = try checkedStrideI32(q_facts.strides[2]),
        .k_s0 = try checkedStrideI32(k_facts.strides[0]),
        .k_s1 = try checkedStrideI32(k_facts.strides[1]),
        .k_s2 = try checkedStrideI32(k_facts.strides[2]),
        .v_s0 = try checkedStrideI32(v_facts.strides[0]),
        .v_s1 = try checkedStrideI32(v_facts.strides[1]),
        .v_s2 = try checkedStrideI32(v_facts.strides[2]),
    };
}

fn selectNaxPrefillQ8Graph(q_len: u32, k_len: u32, opts: NaxPrefillQ8Options) GraphId {
    if (opts.causal and !opts.has_sinks and opts.window == 0 and opts.first_pass and opts.last_pass and
        (q_len % NAX_Q8_BQ) == 0 and (k_len % NAX_Q8_BK) == 0)
    {
        return .nax_prefill_int8_dk256_wn2;
    }
    return .nax_prefill_int8_dk256_wn2_gen;
}

pub fn planNaxPrefillQ8(
    q_facts: op_contract.ArgFacts,
    k_facts: op_contract.ArgFacts,
    v_facts: op_contract.ArgFacts,
    opts: NaxPrefillQ8Options,
) op_contract.Error!NaxPrefillQ8Plan {
    const cfg = try packNaxPrefillQ8Cfg(q_facts, k_facts, v_facts, opts);
    return .{
        .graph_id = selectNaxPrefillQ8Graph(@intCast(cfg.q_len), @intCast(cfg.k_len), opts),
        .grid = .{ @intCast(cfg.nq), @intCast(cfg.h), @intCast(cfg.b) },
        .tg = .{ NAX_Q8_NSG * SIMD_WIDTH, 1, 1 },
        .cfg = cfg,
    };
}

fn naxPrefillQ8Dims(
    facts: *const op_contract.Facts(NaxPrefillQ8Arg),
    opts: NaxPrefillQ8Options,
) op_contract.Error!op_contract.Need(NaxPrefillQ8Arg, NaxPrefillQ8Dims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const sf = facts.get(.sinks) orelse return error.InvalidShape;
    const cfgf = facts.get(.cfg) orelse return error.InvalidShape;
    const qif = facts.get(.qi) orelse return error.InvalidShape;
    const kif = facts.get(.ki) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;

    const cfg = try packNaxPrefillQ8Cfg(qf, kf, vf, opts);
    const b: u32 = @intCast(cfg.b);
    const h: u32 = @intCast(cfg.h);
    const hkv: u32 = h / @as(u32, @intCast(cfg.gqa_factor));
    const q_len: u32 = @intCast(cfg.q_len);
    const k_len: u32 = @intCast(cfg.k_len);
    const nq: u32 = @intCast(cfg.nq);
    const nk: u32 = @intCast(cfg.nk);

    if (qif.ndim != 4 or
        try op_contract.checkedPosDimU32(qif.shape[0]) != b or
        try op_contract.checkedPosDimU32(qif.shape[1]) != h or
        try op_contract.checkedPosDimU32(qif.shape[2]) != q_len or
        try op_contract.checkedPosDimU32(qif.shape[3]) != NAX_Q8_DK)
    {
        return error.InvalidShape;
    }
    if (kif.ndim != 4 or
        try op_contract.checkedPosDimU32(kif.shape[0]) != b or
        try op_contract.checkedPosDimU32(kif.shape[1]) != hkv or
        try op_contract.checkedPosDimU32(kif.shape[2]) != k_len or
        try op_contract.checkedPosDimU32(kif.shape[3]) != NAX_Q8_DK)
    {
        return error.InvalidShape;
    }
    if (opts.has_sinks) {
        if (sf.ndim != 1 or try op_contract.checkedPosDimU32(sf.shape[0]) != h) return error.InvalidShape;
    }
    if (cfgf.ndim != 1 or try op_contract.checkedPosDimU32(cfgf.shape[0]) < 28) return error.InvalidShape;
    if (opts.last_pass) {
        if (outf.ndim != 4 or
            try op_contract.checkedPosDimU32(outf.shape[0]) != b or
            try op_contract.checkedPosDimU32(outf.shape[1]) != h or
            try op_contract.checkedPosDimU32(outf.shape[2]) != q_len or
            try op_contract.checkedPosDimU32(outf.shape[3]) != NAX_Q8_DV)
        {
            return error.InvalidShape;
        }
    }

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, h), try op_contract.checkedMulU64(q_len, NAX_Q8_DK));
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, hkv), try op_contract.checkedMulU64(k_len, NAX_Q8_DK));
    const state_elems = try op_contract.checkedMulU64(
        try op_contract.checkedMulU64(b, h),
        try op_contract.checkedMulU64(try op_contract.checkedMulU64(nq, NAX_Q8_BQ), NAX_Q8_DV + 2),
    );

    return .{
        .dims = .{ .b = b, .h = h, .hkv = hkv, .q_len = q_len, .k_len = k_len, .nq = nq, .nk = nk },
        .elems = .init(.{
            .q = q_elems,
            .k = kv_elems,
            .v = kv_elems,
            .sinks = if (opts.has_sinks) h else 1,
            .state_in = if (opts.first_pass) 1 else state_elems,
            .cfg = 28,
            .qi = q_elems,
            .ki = kv_elems,
            .qs = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, h), nq),
            .ks = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, hkv), nk),
            .out = if (opts.last_pass) q_elems else 1,
            .state_out = if (opts.last_pass) 1 else state_elems,
        }),
    };
}

pub const NAX_PREFILL_Q8_CONTRACT: op_contract.OpContract(NaxPrefillQ8Arg, Route, NaxPrefillQ8Options, NaxPrefillQ8Dims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(NaxPrefillQ8Arg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(NaxPrefillQ8Arg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .state_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .cfg = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .qi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ki = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = @intFromEnum(NaxPrefillQ8Arg.qi), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .qs = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .state_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        fusion_gen.nax_prefill_int8_dk256_wn2_metal_fn,
        fusion_gen.nax_prefill_int8_dk256_wn2_gen_metal_fn,
    } }),
    .dims = naxPrefillQ8Dims,
};

pub fn encodeNaxPrefillQ8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: NaxPrefillQ8Buffers,
    opts: NaxPrefillQ8Options,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(NaxPrefillQ8Arg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .sinks = bufs.sinks.facts(),
        .state_in = bufs.state_in.facts(),
        .cfg = bufs.cfg.facts(),
        .qi = bufs.qi.facts(),
        .ki = bufs.ki.facts(),
        .qs = bufs.qs.facts(),
        .ks = bufs.ks.facts(),
        .out = bufs.out.facts(),
        .state_out = bufs.state_out.facts(),
    });
    const v = try op_contract.validate(&NAX_PREFILL_Q8_CONTRACT, .metal, &facts, opts);
    const gid = selectNaxPrefillQ8Graph(v.dims.q_len, v.dims.k_len, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, gid, true, .{
        .required_tg_threads = NAX_Q8_NSG * SIMD_WIDTH,
        .required_simdgroups = NAX_Q8_NSG,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    const grid = [3]u32{ v.dims.nq, v.dims.h, v.dims.b };
    const tg = [3]u32{ NAX_Q8_NSG * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_nax_prefill_int8_dk256_wn2.single;
    comptime {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (abi.hasParamsBinding()) @compileError("nax_prefill_int8_dk256_wn2 must elide params binding");
    }
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.sinks, comptime bufSlot(root, "sinks"));
    try enc.setTensorReadOnly(bufs.state_in, comptime bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(bufs.cfg, comptime bufSlot(root, "cfg"));
    try enc.setTensorReadOnly(bufs.qi, comptime bufSlot(root, "qi"));
    try enc.setTensorReadOnly(bufs.ki, comptime bufSlot(root, "ki"));
    try enc.setTensorReadOnly(bufs.qs, comptime bufSlot(root, "qs"));
    try enc.setTensorReadOnly(bufs.ks, comptime bufSlot(root, "ks"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.setTensor(bufs.state_out, comptime bufSlot(root, "state_out"));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = gid, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. NAX Attention Q8 Quantizer ────────────────────────────────────────────

pub const NaxAttnQ8QuantOptions = struct {
    tile_rows: u32,
    subtract_mean: bool,
};

pub const NaxAttnQ8QuantBuffers = struct {
    src: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
};

pub const NaxAttnQ8QuantArg = enum(u8) {
    src = 0,
    q_out = 1,
    s_out = 2,
};

pub const NaxAttnQ8QuantDims = struct {
    b: u32,
    heads: u32,
    seq_len: u32,
    n_tiles: u32,
};

fn naxAttnQ8QuantDims(
    facts: *const op_contract.Facts(NaxAttnQ8QuantArg),
    opts: NaxAttnQ8QuantOptions,
) op_contract.Error!op_contract.Need(NaxAttnQ8QuantArg, NaxAttnQ8QuantDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    if (opts.tile_rows == 0) return error.InvalidShape;
    if (sf.ndim != 4 or qf.ndim != 4) return error.InvalidShape;
    const b = try op_contract.checkedPosDimU32(sf.shape[0]);
    const h = try op_contract.checkedPosDimU32(sf.shape[1]);
    const l = try op_contract.checkedPosDimU32(sf.shape[2]);
    const d = try op_contract.checkedPosDimU32(sf.shape[3]);
    if (d != NAX_Q8_DK) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[0]) != b or
        try op_contract.checkedPosDimU32(qf.shape[1]) != h or
        try op_contract.checkedPosDimU32(qf.shape[2]) != l or
        try op_contract.checkedPosDimU32(qf.shape[3]) != NAX_Q8_DK)
    {
        return error.InvalidShape;
    }
    const n_tiles = ceilDivPos(l, opts.tile_rows);
    const elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, h), try op_contract.checkedMulU64(l, NAX_Q8_DK));
    const scale_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, h), n_tiles);
    return .{
        .dims = .{ .b = b, .heads = h, .seq_len = l, .n_tiles = n_tiles },
        .elems = .init(.{
            .src = elems,
            .q_out = elems,
            .s_out = scale_elems,
        }),
    };
}

pub const NAX_ATTN_Q8_QUANT_CONTRACT: op_contract.OpContract(
    NaxAttnQ8QuantArg,
    Route,
    NaxAttnQ8QuantOptions,
    NaxAttnQ8QuantDims,
) = .{
    .args = .init(.{
        .src = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.nax_attn_q8_quant_metal_fn} }),
    .dims = naxAttnQ8QuantDims,
};

pub fn encodeNaxAttnQ8Quant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: NaxAttnQ8QuantBuffers,
    opts: NaxAttnQ8QuantOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(NaxAttnQ8QuantArg) = .init(.{
        .src = bufs.src.facts(),
        .q_out = bufs.q_out.facts(),
        .s_out = bufs.s_out.facts(),
    });
    const v = try op_contract.validate(&NAX_ATTN_Q8_QUANT_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .nax_attn_q8_quant, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    const params_val: NaxAttnQ8QuantParams = .{
        .heads = v.dims.heads,
        .seq_len = v.dims.seq_len,
        .tile_rows = opts.tile_rows,
        .subtract_mean = if (opts.subtract_mean) 1 else 0,
    };
    const grid = [3]u32{ v.dims.n_tiles, v.dims.heads, v.dims.b };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_nax_attn_q8_quant.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.src, comptime bufSlot(root, "src"));
    try enc.setTensor(bufs.q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(bufs.s_out, comptime bufSlot(root, "s_out"));
    try enc.setValue(NaxAttnQ8QuantParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .nax_attn_q8_quant, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. QSA Sparse Block Score INT8 ───────────────────────────────────────────

pub const QsaScoreInt8Options = struct {
    blk_size: u32,
    q_offset: u32,
    is_causal: bool,
};

pub const QsaScoreInt8Buffers = struct {
    q_idx: qs.Tensor,
    k_pool: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    scores: qs.Tensor,
};

pub const QsaScoreInt8Arg = enum(u8) {
    q_idx = 0,
    k_pool = 1,
    q_scale = 2,
    k_scale = 3,
    scores = 4,
};

pub const QsaScoreInt8Dims = struct {
    h_idx: u32,
    s_len: u32,
    nb: u32,
};

fn qsaScoreInt8Dims(
    facts: *const op_contract.Facts(QsaScoreInt8Arg),
    opts: QsaScoreInt8Options,
) op_contract.Error!op_contract.Need(QsaScoreInt8Arg, QsaScoreInt8Dims) {
    const qf = facts.get(.q_idx) orelse return error.InvalidShape;
    const kf = facts.get(.k_pool) orelse return error.InvalidShape;
    const ksf = facts.get(.k_scale) orelse return error.InvalidShape;
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    if (opts.blk_size == 0) return error.InvalidShape;

    const h_idx: u32 = switch (qf.ndim) {
        3 => try op_contract.checkedPosDimU32(qf.shape[0]),
        4 => blk: {
            if (try op_contract.checkedPosDimU32(qf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(qf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    const s_len: u32 = if (qf.ndim == 3)
        try op_contract.checkedPosDimU32(qf.shape[1])
    else
        try op_contract.checkedPosDimU32(qf.shape[2]);
    if (try op_contract.checkedPosDimU32(qf.shape[qf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;

    const nb: u32 = switch (kf.ndim) {
        2 => try op_contract.checkedPosDimU32(kf.shape[0]),
        3 => blk: {
            if (try op_contract.checkedPosDimU32(kf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(kf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    if (try op_contract.checkedPosDimU32(kf.shape[kf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    if (ksf.ndim != 1 or try op_contract.checkedPosDimU32(ksf.shape[0]) != nb) return error.InvalidShape;
    if (sf.ndim != 2 or
        try op_contract.checkedPosDimU32(sf.shape[0]) != s_len or
        try op_contract.checkedPosDimU32(sf.shape[1]) != nb)
    {
        return error.InvalidShape;
    }

    const q_rows = try op_contract.checkedMulU64(h_idx, s_len);
    return .{
        .dims = .{ .h_idx = h_idx, .s_len = s_len, .nb = nb },
        .elems = .init(.{
            .q_idx = try op_contract.checkedMulU64(q_rows, QSA_IDX_DIM),
            .k_pool = try op_contract.checkedMulU64(nb, QSA_IDX_DIM),
            .q_scale = q_rows,
            .k_scale = nb,
            .scores = try op_contract.checkedMulU64(s_len, nb),
        }),
    };
}

pub const QSA_SCORE_INT8_CONTRACT: op_contract.OpContract(
    QsaScoreInt8Arg,
    Route,
    QsaScoreInt8Options,
    QsaScoreInt8Dims,
) = .{
    .args = .init(.{
        .q_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_pool = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = @intFromEnum(QsaScoreInt8Arg.q_idx), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_scale = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_scale = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_int8_metal_fn} }),
    .dims = qsaScoreInt8Dims,
};

pub fn encodeQsaScoreInt8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaScoreInt8Buffers,
    opts: QsaScoreInt8Options,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaScoreInt8Arg) = .init(.{
        .q_idx = bufs.q_idx.facts(),
        .k_pool = bufs.k_pool.facts(),
        .q_scale = bufs.q_scale.facts(),
        .k_scale = bufs.k_scale.facts(),
        .scores = bufs.scores.facts(),
    });
    const v = try op_contract.validate(&QSA_SCORE_INT8_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_score_int8, false, .{
        .required_tg_threads = 4 * SIMD_WIDTH,
        .required_simdgroups = 4,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    const params_val: QsaScoreParams = .{
        .nb = v.dims.nb,
        .s_len = v.dims.s_len,
        .h_idx = v.dims.h_idx,
        .blk_size = opts.blk_size,
        .q_offset = opts.q_offset,
        .is_causal = if (opts.is_causal) 1 else 0,
    };
    const grid = [3]u32{ ceilDivPos(v.dims.nb, 4), v.dims.s_len, 1 };
    const tg = [3]u32{ 4 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_score_int8.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q_idx, comptime bufSlot(root, "q_idx"));
    try enc.setTensorReadOnly(bufs.k_pool, comptime bufSlot(root, "k_pool"));
    try enc.setTensorReadOnly(bufs.q_scale, comptime bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(bufs.k_scale, comptime bufSlot(root, "k_scale"));
    try enc.setTensor(bufs.scores, comptime bufSlot(root, "scores"));
    try enc.setValue(QsaScoreParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_score_int8, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 4. Per-Row 128-Wide INT8 Quantizer ───────────────────────────────────────

pub const Int8RowQuantBuffers = struct {
    src: qs.Tensor,
    q_out: qs.Tensor,
    s_out: qs.Tensor,
};

pub const Int8RowQuantArg = enum(u8) {
    src = 0,
    q_out = 1,
    s_out = 2,
};

pub const Int8RowQuantDims = struct {
    n_rows: u32,
};

fn int8RowQuantDims(
    facts: *const op_contract.Facts(Int8RowQuantArg),
    _: void,
) op_contract.Error!op_contract.Need(Int8RowQuantArg, Int8RowQuantDims) {
    const sf = facts.get(.src) orelse return error.InvalidShape;
    const qf = facts.get(.q_out) orelse return error.InvalidShape;
    if (sf.ndim < 2 or sf.ndim > 4 or qf.ndim != sf.ndim) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(sf.shape[sf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    var rows64: u64 = 1;
    for (0..sf.ndim - 1) |i| {
        const d = try op_contract.checkedPosDimU32(sf.shape[i]);
        if (try op_contract.checkedPosDimU32(qf.shape[i]) != d) return error.InvalidShape;
        rows64 = try op_contract.checkedMulU64(rows64, d);
    }
    if (try op_contract.checkedPosDimU32(qf.shape[qf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    if (rows64 > std.math.maxInt(u32)) return error.InvalidShape;
    const n_rows: u32 = @intCast(rows64);
    const elems = try op_contract.checkedMulU64(rows64, QSA_IDX_DIM);
    return .{
        .dims = .{ .n_rows = n_rows },
        .elems = .init(.{
            .src = elems,
            .q_out = elems,
            .s_out = rows64,
        }),
    };
}

pub const INT8_ROW_QUANT_CONTRACT: op_contract.OpContract(
    Int8RowQuantArg,
    Route,
    void,
    Int8RowQuantDims,
) = .{
    .args = .init(.{
        .src = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .q_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(2, 4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .s_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.int8_row_quant_metal_fn} }),
    .dims = int8RowQuantDims,
};

pub fn encodeInt8RowQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: Int8RowQuantBuffers,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Int8RowQuantArg) = .init(.{
        .src = bufs.src.facts(),
        .q_out = bufs.q_out.facts(),
        .s_out = bufs.s_out.facts(),
    });
    const v = try op_contract.validate(&INT8_ROW_QUANT_CONTRACT, .metal, &facts, {});
    const compiled = try compileAndValidatePipeline(dev, cache, .int8_row_quant, false, .{
        .required_tg_threads = 4 * SIMD_WIDTH,
        .required_simdgroups = 4,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    const params_val: Int8RowQuantParams = .{
        .n_rows = v.dims.n_rows,
    };
    const grid = [3]u32{ ceilDivPos(v.dims.n_rows, 4), 1, 1 };
    const tg = [3]u32{ 4 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_int8_row_quant.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.src, comptime bufSlot(root, "src"));
    try enc.setTensor(bufs.q_out, comptime bufSlot(root, "q_out"));
    try enc.setTensor(bufs.s_out, comptime bufSlot(root, "s_out"));
    try enc.setValue(Int8RowQuantParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .int8_row_quant, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

comptime {
    @setEvalBranchQuota(20_000);
    op_contract.assertValidDecl(&NAX_PREFILL_Q8_CONTRACT);
    op_contract.assertValidDecl(&NAX_ATTN_Q8_QUANT_CONTRACT);
    op_contract.assertValidDecl(&QSA_SCORE_INT8_CONTRACT);
    op_contract.assertValidDecl(&INT8_ROW_QUANT_CONTRACT);
}

test "attn int8: occupancy gate and Q8 prefill cfg planning" {
    try validatePsoOccupancy(
        .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 16384 },
        .{ .required_tg_threads = NAX_Q8_NSG * SIMD_WIDTH, .required_simdgroups = NAX_Q8_NSG, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES },
    );
    try std.testing.expectError(
        error.ThreadgroupSramExceeded,
        validatePsoOccupancy(
            .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 16385 },
            .{ .required_tg_threads = NAX_Q8_NSG * SIMD_WIDTH, .required_simdgroups = NAX_Q8_NSG, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES },
        ),
    );

    const qf: op_contract.ArgFacts = .{
        .dtype = .bfloat16,
        .ndim = 4,
        .shape = .{ 1, 16, 128, 256, 0, 0, 0, 0 },
        .strides = .{ 16 * 128 * 256, 128 * 256, 256, 1, 0, 0, 0, 0 },
        .buffer_id = 1,
        .byte_offset = 0,
    };
    const kf: op_contract.ArgFacts = .{
        .dtype = .bfloat16,
        .ndim = 4,
        .shape = .{ 1, 2, 256, 256, 0, 0, 0, 0 },
        .strides = .{ 2 * 256 * 256, 256 * 256, 256, 1, 0, 0, 0, 0 },
        .buffer_id = 2,
        .byte_offset = 0,
    };
    const vf: op_contract.ArgFacts = .{
        .dtype = .bfloat16,
        .ndim = 4,
        .shape = .{ 1, 2, 256, 256, 0, 0, 0, 0 },
        .strides = .{ 2 * 256 * 256, 256 * 256, 256, 1, 0, 0, 0, 0 },
        .buffer_id = 3,
        .byte_offset = 0,
    };
    const plan = try planNaxPrefillQ8(qf, kf, vf, .{
        .scale = 1.0 / 16.0,
        .window = 0,
        .causal = true,
        .has_sinks = false,
        .first_pass = true,
        .last_pass = true,
        .kb_begin = 0,
        .kb_end = 8,
    });
    try std.testing.expectEqual([3]u32{ 2, 16, 1 }, plan.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, plan.tg);
    try std.testing.expectEqual(@as(i32, 8), plan.cfg.gqa_factor);
    try std.testing.expectEqual(@as(i32, 128), plan.cfg.q_len_off);
}
