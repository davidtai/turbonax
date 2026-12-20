// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Standard BF16 attention graphs (`turbonax-attn` BF16 lane).
//!
//! Covers all 13 Standard BF16 graphs:
//! - NAX prefill attention (`nax_prefill_bf16_dk{128,192}_wn{1,2}`)
//! - Lane decode attention (`lane_attn_{partial,tail,merge}_bf16`)
//! - QSA sparse attention (`qsa_score_bf16`, `qsa_select_topk`, `qsa_gather_prefill_bf16`,
//!   `qsa_gather_decode_partial_bf16`, `qsa_gather_decode_merge_bf16`, `qsa_tree_decode_batch_bf16`)
//!
//! Design invariants:
//! - Zero default field values on all public descriptor, option, plan, and contract structs.
//! - Zero hidden GPU allocations: every output, scratch, and device-cfg buffer is caller-owned.
//! - Every dispatch is CBC `op_contract` validated with exact generated kernel authorization.
//! - Buffer and parameter slots are derived at comptime from `quickgroup_fusion`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const graphs = @import("graphs.zig");

const op_contract = qs.op_contract;

pub const NaxPrefillCfg = graphs.NaxPrefillCfg;
pub const QsaTreeDecodeMetaHeader = graphs.QsaTreeDecodeMetaHeader;
pub const QsaTreeDecodeLaneMeta = graphs.QsaTreeDecodeLaneMeta;
pub const LaneAttnPartialParams = graphs.LaneAttnPartialParams;
pub const LaneAttnTailParams = graphs.LaneAttnTailParams;
pub const LaneAttnMergeParams = graphs.LaneAttnMergeParams;
pub const QsaScoreParams = graphs.QsaScoreParams;
pub const QsaSelectTopKParams = graphs.QsaSelectTopKParams;
pub const QsaGatherPrefillParams = graphs.QsaGatherPrefillParams;
pub const QsaGatherDecodePartialParams = graphs.QsaGatherDecodePartialParams;
pub const QsaGatherDecodeMergeParams = graphs.QsaGatherDecodeMergeParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_STD_BYTES: u32 = 16384;
pub const MAX_STATIC_TG_SRAM_TAIL_BYTES: u32 = 24576;
pub const NAX_PREFILL_BK: u32 = 32;
pub const LANE_HEAD_DIM: u32 = 256;
pub const LANE_CHUNK_KEYS: u32 = 512;
pub const LANE_TILE_KEYS: u32 = 64;
pub const LANE_TAIL_SIMDGROUPS: u32 = 4;
pub const LANE_MAX_PARTIAL_SG: u32 = 16;
pub const QSA_IDX_DIM: u32 = 128;
pub const QSA_MAX_HEAD_DIM: u32 = 256;
pub const QSA_MAX_TREE_LANES: usize = 10;

pub const GraphId = enum(u8) {
    nax_prefill_bf16_dk128_wn1,
    nax_prefill_bf16_dk128_wn2,
    nax_prefill_bf16_dk192_wn1,
    nax_prefill_bf16_dk192_wn2,
    lane_attn_partial_bf16,
    lane_attn_tail_bf16,
    lane_attn_merge_bf16,
    qsa_score_bf16,
    qsa_select_topk,
    qsa_gather_prefill_bf16,
    qsa_gather_decode_partial_bf16,
    qsa_gather_decode_merge_bf16,
    qsa_tree_decode_batch_bf16,
};

pub const NaxPrefillVariant = enum(u8) {
    dk128_wn1,
    dk128_wn2,
    dk192_wn1,
    dk192_wn2,

    pub fn dk(self: NaxPrefillVariant) u32 {
        return switch (self) {
            .dk128_wn1, .dk128_wn2 => 128,
            .dk192_wn1, .dk192_wn2 => 192,
        };
    }

    pub fn dv(self: NaxPrefillVariant) u32 {
        _ = self;
        return 128;
    }

    pub fn wm(self: NaxPrefillVariant) u32 {
        return switch (self) {
            .dk128_wn1, .dk192_wn1 => 4,
            .dk128_wn2, .dk192_wn2 => 2,
        };
    }

    pub fn wn(self: NaxPrefillVariant) u32 {
        return switch (self) {
            .dk128_wn1, .dk192_wn1 => 1,
            .dk128_wn2, .dk192_wn2 => 2,
        };
    }

    pub fn bq(self: NaxPrefillVariant) u32 {
        return self.wm() * 16;
    }

    pub fn nsg(self: NaxPrefillVariant) u32 {
        return self.wm() * self.wn();
    }

    pub fn graphId(self: NaxPrefillVariant) GraphId {
        return switch (self) {
            .dk128_wn1 => .nax_prefill_bf16_dk128_wn1,
            .dk128_wn2 => .nax_prefill_bf16_dk128_wn2,
            .dk192_wn1 => .nax_prefill_bf16_dk192_wn1,
            .dk192_wn2 => .nax_prefill_bf16_dk192_wn2,
        };
    }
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
        @compileError("unknown attn bf16 buffer operand: " ++ name);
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
        .nax_prefill_bf16_dk128_wn1 => .{
            .fn_name_z = fusion_gen.nax_prefill_bf16_dk128_wn1_metal_fn,
            .msl_source = fusion_gen.nax_prefill_bf16_dk128_wn1_metal_msl,
            .math_mode = fusion_gen.nax_prefill_bf16_dk128_wn1_metal_math_mode,
        },
        .nax_prefill_bf16_dk128_wn2 => .{
            .fn_name_z = fusion_gen.nax_prefill_bf16_dk128_wn2_metal_fn,
            .msl_source = fusion_gen.nax_prefill_bf16_dk128_wn2_metal_msl,
            .math_mode = fusion_gen.nax_prefill_bf16_dk128_wn2_metal_math_mode,
        },
        .nax_prefill_bf16_dk192_wn1 => .{
            .fn_name_z = fusion_gen.nax_prefill_bf16_dk192_wn1_metal_fn,
            .msl_source = fusion_gen.nax_prefill_bf16_dk192_wn1_metal_msl,
            .math_mode = fusion_gen.nax_prefill_bf16_dk192_wn1_metal_math_mode,
        },
        .nax_prefill_bf16_dk192_wn2 => .{
            .fn_name_z = fusion_gen.nax_prefill_bf16_dk192_wn2_metal_fn,
            .msl_source = fusion_gen.nax_prefill_bf16_dk192_wn2_metal_msl,
            .math_mode = fusion_gen.nax_prefill_bf16_dk192_wn2_metal_math_mode,
        },
        .lane_attn_partial_bf16 => .{
            .fn_name_z = fusion_gen.lane_attn_partial_bf16_metal_fn,
            .msl_source = fusion_gen.lane_attn_partial_bf16_metal_msl,
            .math_mode = fusion_gen.lane_attn_partial_bf16_metal_math_mode,
        },
        .lane_attn_tail_bf16 => .{
            .fn_name_z = fusion_gen.lane_attn_tail_bf16_metal_fn,
            .msl_source = fusion_gen.lane_attn_tail_bf16_metal_msl,
            .math_mode = fusion_gen.lane_attn_tail_bf16_metal_math_mode,
        },
        .lane_attn_merge_bf16 => .{
            .fn_name_z = fusion_gen.lane_attn_merge_bf16_metal_fn,
            .msl_source = fusion_gen.lane_attn_merge_bf16_metal_msl,
            .math_mode = fusion_gen.lane_attn_merge_bf16_metal_math_mode,
        },
        .qsa_score_bf16 => .{
            .fn_name_z = fusion_gen.qsa_score_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_score_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_score_bf16_metal_math_mode,
        },
        .qsa_select_topk => .{
            .fn_name_z = fusion_gen.qsa_select_topk_metal_fn,
            .msl_source = fusion_gen.qsa_select_topk_metal_msl,
            .math_mode = fusion_gen.qsa_select_topk_metal_math_mode,
        },
        .qsa_gather_prefill_bf16 => .{
            .fn_name_z = fusion_gen.qsa_gather_prefill_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_gather_prefill_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_gather_prefill_bf16_metal_math_mode,
        },
        .qsa_gather_decode_partial_bf16 => .{
            .fn_name_z = fusion_gen.qsa_gather_decode_partial_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_gather_decode_partial_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_gather_decode_partial_bf16_metal_math_mode,
        },
        .qsa_gather_decode_merge_bf16 => .{
            .fn_name_z = fusion_gen.qsa_gather_decode_merge_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_gather_decode_merge_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_gather_decode_merge_bf16_metal_math_mode,
        },
        .qsa_tree_decode_batch_bf16 => .{
            .fn_name_z = fusion_gen.qsa_tree_decode_batch_bf16_metal_fn,
            .msl_source = fusion_gen.qsa_tree_decode_batch_bf16_metal_msl,
            .math_mode = fusion_gen.qsa_tree_decode_batch_bf16_metal_math_mode,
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

// ── 1. NAX Prefill BF16 ──────────────────────────────────────────────────────

pub const NaxPrefillOptions = struct {
    scale: f32,
    window: u32,
    causal: bool,
    has_sinks: bool,
    first_pass: bool,
    last_pass: bool,
    kb_begin: u32,
    kb_end: u32,
};

pub const NaxPrefillBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    sinks: qs.Tensor,
    state_in: qs.Tensor,
    cfg: qs.Tensor,
    out: qs.Tensor,
    state_out: qs.Tensor,
};

pub const NaxPrefillPlan = struct {
    variant: NaxPrefillVariant,
    graph_id: GraphId,
    grid: [3]u32,
    tg: [3]u32,
    cfg: NaxPrefillCfg,
};

pub const NaxPrefillArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    sinks = 3,
    state_in = 4,
    cfg = 5,
    out = 6,
    state_out = 7,
};

pub const NaxPrefillContractScalars = struct {
    variant: NaxPrefillVariant,
    opts: NaxPrefillOptions,
};

pub const NaxPrefillDims = struct {
    b: u32,
    h: u32,
    hkv: u32,
    q_len: u32,
    k_len: u32,
    nq: u32,
    nk: u32,
};

/// Build the 28-word device `cfg` descriptor for `NaxPrefillAttnCore` (BF16).
/// Caller uploads the returned `NaxPrefillCfg` into the `cfg` int32 tensor (zero hidden allocations).
pub fn packNaxPrefillCfg(
    variant: NaxPrefillVariant,
    q_facts: op_contract.ArgFacts,
    k_facts: op_contract.ArgFacts,
    v_facts: op_contract.ArgFacts,
    opts: NaxPrefillOptions,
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
    if (dk != variant.dk() or k_dk != dk or dv != variant.dv()) return error.InvalidShape;
    if ((h % hkv) != 0 or k_len < q_len) return error.InvalidShape;
    if (q_facts.strides[3] != 1 or k_facts.strides[3] != 1 or v_facts.strides[3] != 1) return error.InvalidShape;

    const bq = variant.bq();
    const nq = ceilDivPos(q_len, bq);
    const nk = ceilDivPos(k_len, NAX_PREFILL_BK);
    const nq_aligned = q_len / bq;
    const nk_aligned = k_len / NAX_PREFILL_BK;
    if (opts.kb_begin > opts.kb_end or opts.kb_end > nk) return error.InvalidShape;

    var flags: u32 = 0;
    if (opts.causal) flags |= NaxPrefillCfg.FLAG_CAUSAL;
    if (opts.has_sinks) flags |= NaxPrefillCfg.FLAG_HAS_SINKS;
    if (opts.first_pass) flags |= NaxPrefillCfg.FLAG_FIRST_PASS;
    if (opts.last_pass) flags |= NaxPrefillCfg.FLAG_LAST_PASS;
    if ((q_len % bq) == 0) flags |= NaxPrefillCfg.FLAG_ALIGN_Q;
    if ((k_len % NAX_PREFILL_BK) == 0) flags |= NaxPrefillCfg.FLAG_ALIGN_K;

    const scale_u32: u32 = @bitCast(opts.scale);
    return .{
        .b = @intCast(b),
        .h = @intCast(h),
        .d = @intCast(dk),
        .q_len = @intCast(q_len),
        .k_len = @intCast(k_len),
        .gqa_factor = @intCast(h / hkv),
        .scale_bits = @bitCast(scale_u32),
        .nq = @intCast(nq),
        .nk = @intCast(nk),
        .nq_aligned = @intCast(nq_aligned),
        .nk_aligned = @intCast(nk_aligned),
        .q_len_rem = @intCast(q_len - nq_aligned * bq),
        .k_len_rem = @intCast(k_len - nk_aligned * NAX_PREFILL_BK),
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

pub fn planNaxPrefill(
    variant: NaxPrefillVariant,
    q_facts: op_contract.ArgFacts,
    k_facts: op_contract.ArgFacts,
    v_facts: op_contract.ArgFacts,
    opts: NaxPrefillOptions,
) op_contract.Error!NaxPrefillPlan {
    const cfg = try packNaxPrefillCfg(variant, q_facts, k_facts, v_facts, opts);
    return .{
        .variant = variant,
        .graph_id = variant.graphId(),
        .grid = .{ @intCast(cfg.nq), @intCast(cfg.h), @intCast(cfg.b) },
        .tg = .{ variant.nsg() * SIMD_WIDTH, 1, 1 },
        .cfg = cfg,
    };
}

fn naxPrefillDims(
    facts: *const op_contract.Facts(NaxPrefillArg),
    sc: NaxPrefillContractScalars,
) op_contract.Error!op_contract.Need(NaxPrefillArg, NaxPrefillDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const sf = facts.get(.sinks) orelse return error.InvalidShape;
    const sinf = facts.get(.state_in) orelse return error.InvalidShape;
    const cfgf = facts.get(.cfg) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;
    const soutf = facts.get(.state_out) orelse return error.InvalidShape;

    const cfg = try packNaxPrefillCfg(sc.variant, qf, kf, vf, sc.opts);
    const b: u32 = @intCast(cfg.b);
    const h: u32 = @intCast(cfg.h);
    const hkv: u32 = h / @as(u32, @intCast(cfg.gqa_factor));
    const q_len: u32 = @intCast(cfg.q_len);
    const k_len: u32 = @intCast(cfg.k_len);
    const nq: u32 = @intCast(cfg.nq);
    const nk: u32 = @intCast(cfg.nk);
    const dk: u64 = sc.variant.dk();
    const dv: u64 = sc.variant.dv();
    const bq: u64 = sc.variant.bq();

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, h), try op_contract.checkedMulU64(q_len, dk));
    const k_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, hkv), try op_contract.checkedMulU64(k_len, dk));
    const v_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, hkv), try op_contract.checkedMulU64(k_len, dv));
    const state_elems = try op_contract.checkedMulU64(
        try op_contract.checkedMulU64(b, h),
        try op_contract.checkedMulU64(try op_contract.checkedMulU64(nq, bq), dv + 2),
    );
    const out_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(b, h), try op_contract.checkedMulU64(q_len, dv));

    if (sc.opts.has_sinks) {
        if (sf.ndim != 1 or try op_contract.checkedPosDimU32(sf.shape[0]) != h) return error.InvalidShape;
    }
    if (cfgf.ndim != 1 or try op_contract.checkedPosDimU32(cfgf.shape[0]) < 28) return error.InvalidShape;
    if (sc.opts.last_pass) {
        if (outf.ndim != 4 or
            try op_contract.checkedPosDimU32(outf.shape[0]) != b or
            try op_contract.checkedPosDimU32(outf.shape[1]) != h or
            try op_contract.checkedPosDimU32(outf.shape[2]) != q_len or
            try op_contract.checkedPosDimU32(outf.shape[3]) != sc.variant.dv())
        {
            return error.InvalidShape;
        }
    }
    _ = sinf;
    _ = soutf;

    return .{
        .dims = .{ .b = b, .h = h, .hkv = hkv, .q_len = q_len, .k_len = k_len, .nq = nq, .nk = nk },
        .elems = .init(.{
            .q = q_elems,
            .k = k_elems,
            .v = v_elems,
            .sinks = if (sc.opts.has_sinks) h else 1,
            .state_in = if (sc.opts.first_pass) 1 else state_elems,
            .cfg = 28,
            .out = if (sc.opts.last_pass) out_elems else 1,
            .state_out = if (sc.opts.last_pass) 1 else state_elems,
        }),
    };
}

const NAX_PREFILL_ARGS: std.enums.EnumArray(NaxPrefillArg, op_contract.ArgContract(Route)) = .init(.{
    .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
    .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(NaxPrefillArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
    .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(NaxPrefillArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
    .sinks = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .state_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .cfg = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .state_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
});

pub fn naxPrefillContract(comptime variant: NaxPrefillVariant) op_contract.OpContract(
    NaxPrefillArg,
    Route,
    NaxPrefillContractScalars,
    NaxPrefillDims,
) {
    const sym: [:0]const u8 = switch (variant) {
        .dk128_wn1 => fusion_gen.nax_prefill_bf16_dk128_wn1_metal_fn,
        .dk128_wn2 => fusion_gen.nax_prefill_bf16_dk128_wn2_metal_fn,
        .dk192_wn1 => fusion_gen.nax_prefill_bf16_dk192_wn1_metal_fn,
        .dk192_wn2 => fusion_gen.nax_prefill_bf16_dk192_wn2_metal_fn,
    };
    return .{
        .args = NAX_PREFILL_ARGS,
        .kernels = .init(.{ .metal = &.{sym} }),
        .dims = naxPrefillDims,
    };
}

fn encodeNaxPrefillRoot(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    grid: [3]u32,
    tg: [3]u32,
    bufs: NaxPrefillBuffers,
) qs.Error!void {
    comptime {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (abi.hasParamsBinding()) @compileError("NaxPrefill BF16 graph must elide params binding");
    }
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.sinks, comptime bufSlot(root, "sinks"));
    try enc.setTensorReadOnly(bufs.state_in, comptime bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(bufs.cfg, comptime bufSlot(root, "cfg"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.setTensor(bufs.state_out, comptime bufSlot(root, "state_out"));
    try enc.launchThreadgroups(ticket, grid, tg);
}

pub fn encodeNaxPrefill(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    variant: NaxPrefillVariant,
    bufs: NaxPrefillBuffers,
    opts: NaxPrefillOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(NaxPrefillArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .sinks = bufs.sinks.facts(),
        .state_in = bufs.state_in.facts(),
        .cfg = bufs.cfg.facts(),
        .out = bufs.out.facts(),
        .state_out = bufs.state_out.facts(),
    });
    const scalars: NaxPrefillContractScalars = .{ .variant = variant, .opts = opts };
    const v = switch (variant) {
        inline else => |vr| blk: {
            const c = comptime naxPrefillContract(vr);
            break :blk try op_contract.validate(&c, .metal, &facts, scalars);
        },
    };
    const grid = [3]u32{ v.dims.nq, v.dims.h, v.dims.b };
    const tg = [3]u32{ variant.nsg() * SIMD_WIDTH, 1, 1 };
    const compiled = try compileAndValidatePipeline(dev, cache, variant.graphId(), true, .{
        .required_tg_threads = variant.nsg() * SIMD_WIDTH,
        .required_simdgroups = variant.nsg(),
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const ticket = v.ticket();
    switch (variant) {
        .dk128_wn1 => try encodeNaxPrefillRoot(graphs.graph_nax_prefill_bf16_dk128_wn1.single, enc, ticket, compiled.pso, grid, tg, bufs),
        .dk128_wn2 => try encodeNaxPrefillRoot(graphs.graph_nax_prefill_bf16_dk128_wn2.single, enc, ticket, compiled.pso, grid, tg, bufs),
        .dk192_wn1 => try encodeNaxPrefillRoot(graphs.graph_nax_prefill_bf16_dk192_wn1.single, enc, ticket, compiled.pso, grid, tg, bufs),
        .dk192_wn2 => try encodeNaxPrefillRoot(graphs.graph_nax_prefill_bf16_dk192_wn2.single, enc, ticket, compiled.pso, grid, tg, bufs),
    }
    return .{ .graph_id = variant.graphId(), .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 2. Lane Decode Attention BF16 (Partial, Tail, Merge) ─────────────────────

pub const LanePartialOptions = struct {
    prefix_tiles: u32,
    n_chunks: u32,
    sg: u32,
    scale: f32,
};

pub const LanePartialBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
};

pub const LanePartialArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    po = 3,
    pm = 4,
    pl = 5,
};

pub const LanePartialDims = struct {
    hkv: u32,
    gqa: u32,
    w: u32,
    sga: u32,
    sg: u32,
    n_chunks: u32,
    k_s1: i32,
    k_s2: i32,
    v_s1: i32,
    v_s2: i32,
};

fn lanePartialDims(
    facts: *const op_contract.Facts(LanePartialArg),
    opts: LanePartialOptions,
) op_contract.Error!op_contract.Need(LanePartialArg, LanePartialDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    if (qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(kf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(vf.shape[0]) != 1)
    {
        return error.InvalidShape;
    }
    const h = try op_contract.checkedPosDimU32(qf.shape[1]);
    const w = try op_contract.checkedPosDimU32(qf.shape[2]);
    const d = try op_contract.checkedPosDimU32(qf.shape[3]);
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    const kl = try op_contract.checkedPosDimU32(kf.shape[2]);
    const kd = try op_contract.checkedPosDimU32(kf.shape[3]);
    const vhkv = try op_contract.checkedPosDimU32(vf.shape[1]);
    const vl = try op_contract.checkedPosDimU32(vf.shape[2]);
    const vd = try op_contract.checkedPosDimU32(vf.shape[3]);

    if (d != LANE_HEAD_DIM or kd != LANE_HEAD_DIM or vd != LANE_HEAD_DIM) return error.InvalidShape;
    if (vhkv != hkv or vl != kl or (h % hkv) != 0) return error.InvalidShape;
    const gqa = h / hkv;
    if (gqa > 16) return error.InvalidShape;
    if (opts.prefix_tiles == 0 or (opts.prefix_tiles % LANE_TILE_KEYS) != 0 or opts.prefix_tiles > kl) {
        return error.InvalidShape;
    }
    if (opts.n_chunks == 0 or opts.sg == 0 or opts.sg > LANE_MAX_PARTIAL_SG) return error.InvalidShape;
    if (kf.strides[3] != 1 or vf.strides[3] != 1) return error.InvalidShape;

    const r_rows = gqa * w;
    const sga = ceilDivPos(r_rows, 16);
    const rp: u64 = @as(u64, sga) * 16;
    const pm_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, opts.n_chunks), rp);
    const po_elems = try op_contract.checkedMulU64(pm_elems, LANE_HEAD_DIM);

    return .{
        .dims = .{
            .hkv = hkv,
            .gqa = gqa,
            .w = w,
            .sga = sga,
            .sg = opts.sg,
            .n_chunks = opts.n_chunks,
            .k_s1 = try checkedStrideI32(kf.strides[1]),
            .k_s2 = try checkedStrideI32(kf.strides[2]),
            .v_s1 = try checkedStrideI32(vf.strides[1]),
            .v_s2 = try checkedStrideI32(vf.strides[2]),
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h, w), LANE_HEAD_DIM),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, kl), LANE_HEAD_DIM),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, kl), LANE_HEAD_DIM),
            .po = po_elems,
            .pm = pm_elems,
            .pl = pm_elems,
        }),
    };
}

pub const LANE_PARTIAL_CONTRACT: op_contract.OpContract(LanePartialArg, Route, LanePartialOptions, LanePartialDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(LanePartialArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(LanePartialArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .po = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pm = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pl = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.lane_attn_partial_bf16_metal_fn} }),
    .dims = lanePartialDims,
};

pub fn encodeLanePartial(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: LanePartialBuffers,
    opts: LanePartialOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LanePartialArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .po = bufs.po.facts(),
        .pm = bufs.pm.facts(),
        .pl = bufs.pl.facts(),
    });
    const v = try op_contract.validate(&LANE_PARTIAL_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .lane_attn_partial_bf16, true, .{
        .required_tg_threads = v.dims.sg * SIMD_WIDTH,
        .required_simdgroups = v.dims.sg,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: LaneAttnPartialParams = .{
        .gqa = v.dims.gqa,
        .sg = v.dims.sg,
        .prefix_tiles = opts.prefix_tiles,
        .n_chunks = v.dims.n_chunks,
        .window_rows = v.dims.w,
        .sga = v.dims.sga,
        .scale = opts.scale,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
    };
    const grid = [3]u32{ v.dims.hkv, v.dims.n_chunks, ceilDivPos(v.dims.sga, v.dims.sg) };
    const tg = [3]u32{ v.dims.sg * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_lane_attn_partial_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensor(bufs.po, comptime bufSlot(root, "po"));
    try enc.setTensor(bufs.pm, comptime bufSlot(root, "pm"));
    try enc.setTensor(bufs.pl, comptime bufSlot(root, "pl"));
    try enc.setValue(LaneAttnPartialParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .lane_attn_partial_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub const LaneTailOptions = struct {
    prefix_len: u32,
    prefix_tiles: u32,
    ncb: u32,
    ca: u32,
    rpa: u32,
    maxd: u32,
    scale: f32,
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

pub const LaneTailArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    paths = 3,
    depths = 4,
    poa = 5,
    pma = 6,
    pla = 7,
    po = 8,
    pm = 9,
    pl = 10,
};

pub const LaneTailDims = struct {
    hkv: u32,
    gqa: u32,
    w: u32,
    k_s1: i32,
    k_s2: i32,
    v_s1: i32,
    v_s2: i32,
};

fn laneTailDims(
    facts: *const op_contract.Facts(LaneTailArg),
    opts: LaneTailOptions,
) op_contract.Error!op_contract.Need(LaneTailArg, LaneTailDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const df = facts.get(.depths) orelse return error.InvalidShape;
    if (qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(qf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(kf.shape[0]) != 1 or
        try op_contract.checkedPosDimU32(vf.shape[0]) != 1)
    {
        return error.InvalidShape;
    }
    const h = try op_contract.checkedPosDimU32(qf.shape[1]);
    const w = try op_contract.checkedPosDimU32(qf.shape[2]);
    const d = try op_contract.checkedPosDimU32(qf.shape[3]);
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    const kl = try op_contract.checkedPosDimU32(kf.shape[2]);
    const kd = try op_contract.checkedPosDimU32(kf.shape[3]);
    const vhkv = try op_contract.checkedPosDimU32(vf.shape[1]);
    const vl = try op_contract.checkedPosDimU32(vf.shape[2]);
    const vd = try op_contract.checkedPosDimU32(vf.shape[3]);

    if (d != LANE_HEAD_DIM or kd != LANE_HEAD_DIM or vd != LANE_HEAD_DIM) return error.InvalidShape;
    if (vhkv != hkv or vl != kl or (h % hkv) != 0) return error.InvalidShape;
    const gqa = h / hkv;
    if (gqa > 16 or opts.ncb == 0 or opts.maxd == 0) return error.InvalidShape;
    if (opts.prefix_tiles > opts.prefix_len or (opts.prefix_tiles % LANE_TILE_KEYS) != 0) return error.InvalidShape;
    if (opts.prefix_len > kl) return error.InvalidShape;
    if (df.ndim != 1 or try op_contract.checkedPosDimU32(df.shape[0]) != w) return error.InvalidShape;
    if (kf.strides[3] != 1 or vf.strides[3] != 1) return error.InvalidShape;

    const nb = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, opts.ncb), try op_contract.checkedMulU64(w, 16));
    const po_elems = try op_contract.checkedMulU64(nb, LANE_HEAD_DIM);
    const has_prefix_resume = (opts.prefix_tiles > (opts.prefix_tiles / LANE_CHUNK_KEYS) * LANE_CHUNK_KEYS);
    const pma_elems: u64 = if (has_prefix_resume)
        try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, opts.ca), opts.rpa)
    else
        1;
    const poa_elems: u64 = if (has_prefix_resume)
        try op_contract.checkedMulU64(pma_elems, LANE_HEAD_DIM)
    else
        1;

    return .{
        .dims = .{
            .hkv = hkv,
            .gqa = gqa,
            .w = w,
            .k_s1 = try checkedStrideI32(kf.strides[1]),
            .k_s2 = try checkedStrideI32(kf.strides[2]),
            .v_s1 = try checkedStrideI32(vf.strides[1]),
            .v_s2 = try checkedStrideI32(vf.strides[2]),
        },
        .elems = .init(.{
            .q = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h, w), LANE_HEAD_DIM),
            .k = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, kl), LANE_HEAD_DIM),
            .v = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, kl), LANE_HEAD_DIM),
            .paths = try op_contract.checkedMulU64(w, opts.maxd),
            .depths = w,
            .poa = poa_elems,
            .pma = pma_elems,
            .pla = pma_elems,
            .po = po_elems,
            .pm = nb,
            .pl = nb,
        }),
    };
}

pub const LANE_TAIL_CONTRACT: op_contract.OpContract(LaneTailArg, Route, LaneTailOptions, LaneTailDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(LaneTailArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(LaneTailArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .paths = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .depths = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .poa = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .po = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pm = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pl = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.lane_attn_tail_bf16_metal_fn} }),
    .dims = laneTailDims,
};

pub fn encodeLaneTail(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: LaneTailBuffers,
    opts: LaneTailOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LaneTailArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .paths = bufs.paths.facts(),
        .depths = bufs.depths.facts(),
        .poa = bufs.poa.facts(),
        .pma = bufs.pma.facts(),
        .pla = bufs.pla.facts(),
        .po = bufs.po.facts(),
        .pm = bufs.pm.facts(),
        .pl = bufs.pl.facts(),
    });
    const v = try op_contract.validate(&LANE_TAIL_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .lane_attn_tail_bf16, true, .{
        .required_tg_threads = LANE_TAIL_SIMDGROUPS * SIMD_WIDTH,
        .required_simdgroups = LANE_TAIL_SIMDGROUPS,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_TAIL_BYTES,
    });
    const params_val: LaneAttnTailParams = .{
        .gqa = v.dims.gqa,
        .prefix_len = opts.prefix_len,
        .prefix_tiles = opts.prefix_tiles,
        .window_rows = v.dims.w,
        .ncb = opts.ncb,
        .ca = opts.ca,
        .rpa = opts.rpa,
        .maxd = opts.maxd,
        .scale = opts.scale,
        .k_s1 = v.dims.k_s1,
        .k_s2 = v.dims.k_s2,
        .v_s1 = v.dims.v_s1,
        .v_s2 = v.dims.v_s2,
    };
    const grid = [3]u32{ v.dims.hkv, opts.ncb, v.dims.w };
    const tg = [3]u32{ LANE_TAIL_SIMDGROUPS * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_lane_attn_tail_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.paths, comptime bufSlot(root, "paths"));
    try enc.setTensorReadOnly(bufs.depths, comptime bufSlot(root, "depths"));
    try enc.setTensorReadOnly(bufs.poa, comptime bufSlot(root, "poa"));
    try enc.setTensorReadOnly(bufs.pma, comptime bufSlot(root, "pma"));
    try enc.setTensorReadOnly(bufs.pla, comptime bufSlot(root, "pla"));
    try enc.setTensor(bufs.po, comptime bufSlot(root, "po"));
    try enc.setTensor(bufs.pm, comptime bufSlot(root, "pm"));
    try enc.setTensor(bufs.pl, comptime bufSlot(root, "pl"));
    try enc.setValue(LaneAttnTailParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .lane_attn_tail_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub const LaneMergeOptions = struct {
    gqa: u32,
    prefix_tiles: u32,
    ncb: u32,
    ca: u32,
    rpa: u32,
};

pub const LaneMergeBuffers = struct {
    poa: qs.Tensor,
    pma: qs.Tensor,
    pla: qs.Tensor,
    pob: qs.Tensor,
    pmb: qs.Tensor,
    plb: qs.Tensor,
    out: qs.Tensor,
};

pub const LaneMergeArg = enum(u8) {
    poa = 0,
    pma = 1,
    pla = 2,
    pob = 3,
    pmb = 4,
    plb = 5,
    out = 6,
};

pub const LaneMergeDims = struct {
    hkv: u32,
    gqa: u32,
    w: u32,
};

fn laneMergeDims(
    facts: *const op_contract.Facts(LaneMergeArg),
    opts: LaneMergeOptions,
) op_contract.Error!op_contract.Need(LaneMergeArg, LaneMergeDims) {
    const outf = facts.get(.out) orelse return error.InvalidShape;
    if (outf.ndim != 4 or try op_contract.checkedPosDimU32(outf.shape[0]) != 1) return error.InvalidShape;
    const h = try op_contract.checkedPosDimU32(outf.shape[1]);
    const w = try op_contract.checkedPosDimU32(outf.shape[2]);
    const d = try op_contract.checkedPosDimU32(outf.shape[3]);
    if (d != LANE_HEAD_DIM or opts.gqa == 0 or opts.gqa > 16 or (h % opts.gqa) != 0) return error.InvalidShape;
    if (opts.ncb == 0) return error.InvalidShape;
    const hkv = h / opts.gqa;
    const ct = opts.prefix_tiles / LANE_CHUNK_KEYS;
    const pma_elems: u64 = if (ct > 0)
        try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, opts.ca), opts.rpa)
    else
        1;
    const poa_elems: u64 = if (ct > 0)
        try op_contract.checkedMulU64(pma_elems, LANE_HEAD_DIM)
    else
        1;
    const pmb_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(hkv, opts.ncb), try op_contract.checkedMulU64(w, 16));
    const pob_elems = try op_contract.checkedMulU64(pmb_elems, LANE_HEAD_DIM);

    return .{
        .dims = .{ .hkv = hkv, .gqa = opts.gqa, .w = w },
        .elems = .init(.{
            .poa = poa_elems,
            .pma = pma_elems,
            .pla = pma_elems,
            .pob = pob_elems,
            .pmb = pmb_elems,
            .plb = pmb_elems,
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h, w), LANE_HEAD_DIM),
        }),
    };
}

pub const LANE_MERGE_CONTRACT: op_contract.OpContract(LaneMergeArg, Route, LaneMergeOptions, LaneMergeDims) = .{
    .args = .init(.{
        .poa = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pob = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pmb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .plb = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.lane_attn_merge_bf16_metal_fn} }),
    .dims = laneMergeDims,
};

pub fn encodeLaneMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: LaneMergeBuffers,
    opts: LaneMergeOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(LaneMergeArg) = .init(.{
        .poa = bufs.poa.facts(),
        .pma = bufs.pma.facts(),
        .pla = bufs.pla.facts(),
        .pob = bufs.pob.facts(),
        .pmb = bufs.pmb.facts(),
        .plb = bufs.plb.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&LANE_MERGE_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .lane_attn_merge_bf16, false, .{
        .required_tg_threads = SIMD_WIDTH,
        .required_simdgroups = 1,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: LaneAttnMergeParams = .{
        .gqa = v.dims.gqa,
        .prefix_tiles = opts.prefix_tiles,
        .window_rows = v.dims.w,
        .ncb = opts.ncb,
        .ca = opts.ca,
        .rpa = opts.rpa,
    };
    const grid = [3]u32{ v.dims.hkv, v.dims.w * v.dims.gqa, 1 };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_lane_attn_merge_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.poa, comptime bufSlot(root, "poa"));
    try enc.setTensorReadOnly(bufs.pma, comptime bufSlot(root, "pma"));
    try enc.setTensorReadOnly(bufs.pla, comptime bufSlot(root, "pla"));
    try enc.setTensorReadOnly(bufs.pob, comptime bufSlot(root, "pob"));
    try enc.setTensorReadOnly(bufs.pmb, comptime bufSlot(root, "pmb"));
    try enc.setTensorReadOnly(bufs.plb, comptime bufSlot(root, "plb"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.setValue(LaneAttnMergeParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .lane_attn_merge_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

// ── 3. QSA Sparse Attention BF16 ─────────────────────────────────────────────

pub const QsaScoreOptions = struct {
    blk_size: u32,
    q_offset: u32,
    is_causal: bool,
};

pub const QsaScoreBuffers = struct {
    q_idx: qs.Tensor,
    k_pool: qs.Tensor,
    scores: qs.Tensor,
};

pub const QsaScoreArg = enum(u8) {
    q_idx = 0,
    k_pool = 1,
    scores = 2,
};

pub const QsaScoreDims = struct {
    h_idx: u32,
    s_len: u32,
    nb: u32,
};

fn qsaScoreDims(
    facts: *const op_contract.Facts(QsaScoreArg),
    opts: QsaScoreOptions,
) op_contract.Error!op_contract.Need(QsaScoreArg, QsaScoreDims) {
    const qf = facts.get(.q_idx) orelse return error.InvalidShape;
    const kf = facts.get(.k_pool) orelse return error.InvalidShape;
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
    const qd: u32 = try op_contract.checkedPosDimU32(qf.shape[qf.ndim - 1]);
    if (qd != QSA_IDX_DIM) return error.InvalidShape;

    const nb: u32 = switch (kf.ndim) {
        2 => try op_contract.checkedPosDimU32(kf.shape[0]),
        3 => blk: {
            if (try op_contract.checkedPosDimU32(kf.shape[0]) != 1) return error.InvalidShape;
            break :blk try op_contract.checkedPosDimU32(kf.shape[1]);
        },
        else => return error.InvalidShape,
    };
    if (try op_contract.checkedPosDimU32(kf.shape[kf.ndim - 1]) != QSA_IDX_DIM) return error.InvalidShape;
    if (sf.ndim != 2 or
        try op_contract.checkedPosDimU32(sf.shape[0]) != s_len or
        try op_contract.checkedPosDimU32(sf.shape[1]) != nb)
    {
        return error.InvalidShape;
    }

    return .{
        .dims = .{ .h_idx = h_idx, .s_len = s_len, .nb = nb },
        .elems = .init(.{
            .q_idx = try op_contract.checkedMulU64(try op_contract.checkedMulU64(h_idx, s_len), QSA_IDX_DIM),
            .k_pool = try op_contract.checkedMulU64(nb, QSA_IDX_DIM),
            .scores = try op_contract.checkedMulU64(s_len, nb),
        }),
    };
}

pub const QSA_SCORE_BF16_CONTRACT: op_contract.OpContract(QsaScoreArg, Route, QsaScoreOptions, QsaScoreDims) = .{
    .args = .init(.{
        .q_idx = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k_pool = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(2, 3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaScoreArg.q_idx), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scores = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_score_bf16_metal_fn} }),
    .dims = qsaScoreDims,
};

pub fn encodeQsaScore(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaScoreBuffers,
    opts: QsaScoreOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaScoreArg) = .init(.{
        .q_idx = bufs.q_idx.facts(),
        .k_pool = bufs.k_pool.facts(),
        .scores = bufs.scores.facts(),
    });
    const v = try op_contract.validate(&QSA_SCORE_BF16_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_score_bf16, false, .{
        .required_tg_threads = 4 * SIMD_WIDTH,
        .required_simdgroups = 4,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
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
    const root = graphs.graph_qsa_score_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q_idx, comptime bufSlot(root, "q_idx"));
    try enc.setTensorReadOnly(bufs.k_pool, comptime bufSlot(root, "k_pool"));
    try enc.setTensor(bufs.scores, comptime bufSlot(root, "scores"));
    try enc.setValue(QsaScoreParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_score_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub const QsaSelectTopKBuffers = struct {
    scores: qs.Tensor,
    ids: qs.Tensor,
};

pub const QsaSelectTopKArg = enum(u8) {
    scores = 0,
    ids = 1,
};

pub const QsaSelectTopKDims = struct {
    n_rows: u32,
    nb: u32,
    ktop: u32,
};

fn qsaSelectTopKDims(
    facts: *const op_contract.Facts(QsaSelectTopKArg),
    _: void,
) op_contract.Error!op_contract.Need(QsaSelectTopKArg, QsaSelectTopKDims) {
    const sf = facts.get(.scores) orelse return error.InvalidShape;
    const idf = facts.get(.ids) orelse return error.InvalidShape;
    if (sf.ndim != 2 or idf.ndim != 2) return error.InvalidShape;
    const n_rows = try op_contract.checkedPosDimU32(sf.shape[0]);
    const nb = try op_contract.checkedPosDimU32(sf.shape[1]);
    if (try op_contract.checkedPosDimU32(idf.shape[0]) != n_rows) return error.InvalidShape;
    const ktop = try op_contract.checkedPosDimU32(idf.shape[1]);
    return .{
        .dims = .{ .n_rows = n_rows, .nb = nb, .ktop = ktop },
        .elems = .init(.{
            .scores = try op_contract.checkedMulU64(n_rows, nb),
            .ids = try op_contract.checkedMulU64(n_rows, ktop),
        }),
    };
}

pub const QSA_SELECT_TOPK_CONTRACT: op_contract.OpContract(QsaSelectTopKArg, Route, void, QsaSelectTopKDims) = .{
    .args = .init(.{
        .scores = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .ids = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_select_topk_metal_fn} }),
    .dims = qsaSelectTopKDims,
};

pub fn encodeQsaSelectTopK(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaSelectTopKBuffers,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaSelectTopKArg) = .init(.{
        .scores = bufs.scores.facts(),
        .ids = bufs.ids.facts(),
    });
    const v = try op_contract.validate(&QSA_SELECT_TOPK_CONTRACT, .metal, &facts, {});
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_select_topk, false, .{
        .required_tg_threads = 8 * SIMD_WIDTH,
        .required_simdgroups = 8,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaSelectTopKParams = .{
        .n_rows = v.dims.n_rows,
        .nb = v.dims.nb,
        .ktop = v.dims.ktop,
    };
    const grid = [3]u32{ v.dims.n_rows, 1, 1 };
    const tg = [3]u32{ 8 * SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_select_topk.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.scores, comptime bufSlot(root, "scores"));
    try enc.setTensor(bufs.ids, comptime bufSlot(root, "ids"));
    try enc.setValue(QsaSelectTopKParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_select_topk, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

fn parse3Or4HeadTensor(f: op_contract.ArgFacts) op_contract.Error!struct { heads: u32, len: u32, d: u32 } {
    return switch (f.ndim) {
        3 => .{
            .heads = try op_contract.checkedPosDimU32(f.shape[0]),
            .len = try op_contract.checkedPosDimU32(f.shape[1]),
            .d = try op_contract.checkedPosDimU32(f.shape[2]),
        },
        4 => blk: {
            if (try op_contract.checkedPosDimU32(f.shape[0]) != 1) return error.InvalidShape;
            break :blk .{
                .heads = try op_contract.checkedPosDimU32(f.shape[1]),
                .len = try op_contract.checkedPosDimU32(f.shape[2]),
                .d = try op_contract.checkedPosDimU32(f.shape[3]),
            };
        },
        else => error.InvalidShape,
    };
}

pub const QsaGatherPrefillOptions = struct {
    blk_size: u32,
    q_offset: u32,
    local_tail: bool,
    scale: f32,
};

pub const QsaGatherPrefillBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    blk_ids: qs.Tensor,
    out: qs.Tensor,
};

pub const QsaGatherPrefillArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    blk_ids = 3,
    out = 4,
};

pub const QsaGatherPrefillDims = struct {
    hq: u32,
    hkv: u32,
    s_len: u32,
    kv_len: u32,
    d_head: u32,
    ktop: u32,
};

fn qsaGatherPrefillDims(
    facts: *const op_contract.Facts(QsaGatherPrefillArg),
    opts: QsaGatherPrefillOptions,
) op_contract.Error!op_contract.Need(QsaGatherPrefillArg, QsaGatherPrefillDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const bf = facts.get(.blk_ids) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;
    if (opts.blk_size == 0) return error.InvalidShape;

    const qd = try parse3Or4HeadTensor(qf);
    const kd = try parse3Or4HeadTensor(kf);
    const vd = try parse3Or4HeadTensor(vf);
    const od = try parse3Or4HeadTensor(outf);
    if (qd.d == 0 or (qd.d % 32) != 0 or qd.d > QSA_MAX_HEAD_DIM) return error.InvalidShape;
    if (kd.d != qd.d or vd.d != qd.d or vd.heads != kd.heads or vd.len != kd.len) return error.InvalidShape;
    if ((qd.heads % kd.heads) != 0) return error.InvalidShape;
    if (od.heads != qd.heads or od.len != qd.len or od.d != qd.d) return error.InvalidShape;
    if (bf.ndim != 2 or try op_contract.checkedPosDimU32(bf.shape[0]) != qd.len) return error.InvalidShape;
    const ktop = try op_contract.checkedPosDimU32(bf.shape[1]);

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(qd.heads, qd.len), qd.d);
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(kd.heads, kd.len), kd.d);

    return .{
        .dims = .{
            .hq = qd.heads,
            .hkv = kd.heads,
            .s_len = qd.len,
            .kv_len = kd.len,
            .d_head = qd.d,
            .ktop = ktop,
        },
        .elems = .init(.{
            .q = q_elems,
            .k = kv_elems,
            .v = kv_elems,
            .blk_ids = try op_contract.checkedMulU64(qd.len, ktop),
            .out = q_elems,
        }),
    };
}

pub const QSA_GATHER_PREFILL_CONTRACT: op_contract.OpContract(QsaGatherPrefillArg, Route, QsaGatherPrefillOptions, QsaGatherPrefillDims) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherPrefillArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherPrefillArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .blk_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherPrefillArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_gather_prefill_bf16_metal_fn} }),
    .dims = qsaGatherPrefillDims,
};

pub fn encodeQsaGatherPrefill(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaGatherPrefillBuffers,
    opts: QsaGatherPrefillOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaGatherPrefillArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .blk_ids = bufs.blk_ids.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&QSA_GATHER_PREFILL_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_gather_prefill_bf16, false, .{
        .required_tg_threads = SIMD_WIDTH,
        .required_simdgroups = 1,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaGatherPrefillParams = .{
        .hq = v.dims.hq,
        .hkv = v.dims.hkv,
        .s_len = v.dims.s_len,
        .kv_len = v.dims.kv_len,
        .d_head = v.dims.d_head,
        .ktop = v.dims.ktop,
        .blk_size = opts.blk_size,
        .q_offset = opts.q_offset,
        .local_tail = if (opts.local_tail) 1 else 0,
        .scale = opts.scale,
    };
    const grid = [3]u32{ v.dims.s_len, v.dims.hq, 1 };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_gather_prefill_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.blk_ids, comptime bufSlot(root, "blk_ids"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.setValue(QsaGatherPrefillParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_gather_prefill_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub const QsaGatherDecodePartialOptions = struct {
    n_splits: u32,
    blk_size: u32,
    q_offset: u32,
    local_tail: bool,
    scale: f32,
};

pub const QsaGatherDecodePartialBuffers = struct {
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    blk_ids: qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
};

pub const QsaGatherDecodePartialArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    blk_ids = 3,
    pacc = 4,
    pml = 5,
};

fn qsaGatherDecodePartialDims(
    facts: *const op_contract.Facts(QsaGatherDecodePartialArg),
    opts: QsaGatherDecodePartialOptions,
) op_contract.Error!op_contract.Need(QsaGatherDecodePartialArg, QsaGatherPrefillDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const bf = facts.get(.blk_ids) orelse return error.InvalidShape;
    if (opts.n_splits == 0 or opts.blk_size == 0) return error.InvalidShape;

    const qd = try parse3Or4HeadTensor(qf);
    const kd = try parse3Or4HeadTensor(kf);
    const vd = try parse3Or4HeadTensor(vf);
    if (qd.d == 0 or (qd.d % 32) != 0 or qd.d > QSA_MAX_HEAD_DIM) return error.InvalidShape;
    if (kd.d != qd.d or vd.d != qd.d or vd.heads != kd.heads or vd.len != kd.len) return error.InvalidShape;
    if ((qd.heads % kd.heads) != 0) return error.InvalidShape;
    if (bf.ndim != 2 or try op_contract.checkedPosDimU32(bf.shape[0]) != qd.len) return error.InvalidShape;
    const ktop = try op_contract.checkedPosDimU32(bf.shape[1]);

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(qd.heads, qd.len), qd.d);
    const kv_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(kd.heads, kd.len), kd.d);
    const prows = try op_contract.checkedMulU64(try op_contract.checkedMulU64(qd.len, qd.heads), opts.n_splits);

    return .{
        .dims = .{
            .hq = qd.heads,
            .hkv = kd.heads,
            .s_len = qd.len,
            .kv_len = kd.len,
            .d_head = qd.d,
            .ktop = ktop,
        },
        .elems = .init(.{
            .q = q_elems,
            .k = kv_elems,
            .v = kv_elems,
            .blk_ids = try op_contract.checkedMulU64(qd.len, ktop),
            .pacc = try op_contract.checkedMulU64(prows, qd.d),
            .pml = try op_contract.checkedMulU64(prows, 2),
        }),
    };
}

pub const QSA_GATHER_DECODE_PARTIAL_CONTRACT: op_contract.OpContract(
    QsaGatherDecodePartialArg,
    Route,
    QsaGatherDecodePartialOptions,
    QsaGatherPrefillDims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherDecodePartialArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = @intFromEnum(QsaGatherDecodePartialArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .blk_ids = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_gather_decode_partial_bf16_metal_fn} }),
    .dims = qsaGatherDecodePartialDims,
};

pub fn encodeQsaGatherDecodePartial(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaGatherDecodePartialBuffers,
    opts: QsaGatherDecodePartialOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaGatherDecodePartialArg) = .init(.{
        .q = bufs.q.facts(),
        .k = bufs.k.facts(),
        .v = bufs.v.facts(),
        .blk_ids = bufs.blk_ids.facts(),
        .pacc = bufs.pacc.facts(),
        .pml = bufs.pml.facts(),
    });
    const v = try op_contract.validate(&QSA_GATHER_DECODE_PARTIAL_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_gather_decode_partial_bf16, false, .{
        .required_tg_threads = SIMD_WIDTH,
        .required_simdgroups = 1,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaGatherDecodePartialParams = .{
        .n_splits = opts.n_splits,
        .hq = v.dims.hq,
        .hkv = v.dims.hkv,
        .s_len = v.dims.s_len,
        .kv_len = v.dims.kv_len,
        .d_head = v.dims.d_head,
        .ktop = v.dims.ktop,
        .blk_size = opts.blk_size,
        .q_offset = opts.q_offset,
        .local_tail = if (opts.local_tail) 1 else 0,
        .scale = opts.scale,
    };
    const grid = [3]u32{ opts.n_splits, v.dims.hq, v.dims.s_len };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_gather_decode_partial_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(bufs.v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(bufs.blk_ids, comptime bufSlot(root, "blk_ids"));
    try enc.setTensor(bufs.pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensor(bufs.pml, comptime bufSlot(root, "pml"));
    try enc.setValue(QsaGatherDecodePartialParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_gather_decode_partial_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub const QsaGatherDecodeMergeOptions = struct {
    n_splits: u32,
};

pub const QsaGatherDecodeMergeBuffers = struct {
    pacc: qs.Tensor,
    pml: qs.Tensor,
    out: qs.Tensor,
};

pub const QsaGatherDecodeMergeArg = enum(u8) {
    pacc = 0,
    pml = 1,
    out = 2,
};

pub const QsaGatherDecodeMergeDims = struct {
    hq: u32,
    s_len: u32,
    d_head: u32,
};

fn qsaGatherDecodeMergeDims(
    facts: *const op_contract.Facts(QsaGatherDecodeMergeArg),
    opts: QsaGatherDecodeMergeOptions,
) op_contract.Error!op_contract.Need(QsaGatherDecodeMergeArg, QsaGatherDecodeMergeDims) {
    const outf = facts.get(.out) orelse return error.InvalidShape;
    if (opts.n_splits == 0) return error.InvalidShape;
    const od = try parse3Or4HeadTensor(outf);
    if (od.d == 0 or (od.d % 32) != 0 or od.d > QSA_MAX_HEAD_DIM) return error.InvalidShape;
    const prows = try op_contract.checkedMulU64(try op_contract.checkedMulU64(od.len, od.heads), opts.n_splits);
    return .{
        .dims = .{ .hq = od.heads, .s_len = od.len, .d_head = od.d },
        .elems = .init(.{
            .pacc = try op_contract.checkedMulU64(prows, od.d),
            .pml = try op_contract.checkedMulU64(prows, 2),
            .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(od.heads, od.len), od.d),
        }),
    };
}

pub const QSA_GATHER_DECODE_MERGE_CONTRACT: op_contract.OpContract(
    QsaGatherDecodeMergeArg,
    Route,
    QsaGatherDecodeMergeOptions,
    QsaGatherDecodeMergeDims,
) = .{
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(3, 4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_gather_decode_merge_bf16_metal_fn} }),
    .dims = qsaGatherDecodeMergeDims,
};

pub fn encodeQsaGatherDecodeMerge(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaGatherDecodeMergeBuffers,
    opts: QsaGatherDecodeMergeOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaGatherDecodeMergeArg) = .init(.{
        .pacc = bufs.pacc.facts(),
        .pml = bufs.pml.facts(),
        .out = bufs.out.facts(),
    });
    const v = try op_contract.validate(&QSA_GATHER_DECODE_MERGE_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_gather_decode_merge_bf16, false, .{
        .required_tg_threads = SIMD_WIDTH,
        .required_simdgroups = 1,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const params_val: QsaGatherDecodeMergeParams = .{
        .n_splits = opts.n_splits,
        .hq = v.dims.hq,
        .s_len = v.dims.s_len,
        .d_head = v.dims.d_head,
    };
    const grid = [3]u32{ v.dims.s_len, v.dims.hq, 1 };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_gather_decode_merge_bf16.single;
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(bufs.pml, comptime bufSlot(root, "pml"));
    try enc.setTensor(bufs.out, comptime bufSlot(root, "out"));
    try enc.setValue(QsaGatherDecodeMergeParams, &params_val, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_gather_decode_merge_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

pub const QsaTreeDecodeBatchOptions = struct {
    n_lanes: u32,
    n_splits: u32,
    hq: u32,
    total_q: u32,
    d_head: u32,
};

pub const QsaTreeDecodeBatchBuffers = struct {
    q: qs.Tensor,
    nk: qs.Tensor,
    nv: qs.Tensor,
    blk: qs.Tensor,
    meta: qs.Tensor,
    tk: [QSA_MAX_TREE_LANES]qs.Tensor,
    tv: [QSA_MAX_TREE_LANES]qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
};

pub const QsaTreeDecodeBatchArg = enum(u8) {
    q = 0,
    nk = 1,
    nv = 2,
    blk = 3,
    meta = 4,
    tk0 = 5,
    tk1 = 6,
    tk2 = 7,
    tk3 = 8,
    tk4 = 9,
    tk5 = 10,
    tk6 = 11,
    tk7 = 12,
    tk8 = 13,
    tk9 = 14,
    tv0 = 15,
    tv1 = 16,
    tv2 = 17,
    tv3 = 18,
    tv4 = 19,
    tv5 = 20,
    tv6 = 21,
    tv7 = 22,
    tv8 = 23,
    tv9 = 24,
    pacc = 25,
    pml = 26,
};

fn qsaTreeDecodeBatchDims(
    facts: *const op_contract.Facts(QsaTreeDecodeBatchArg),
    opts: QsaTreeDecodeBatchOptions,
) op_contract.Error!op_contract.Need(QsaTreeDecodeBatchArg, QsaTreeDecodeBatchOptions) {
    if (opts.n_lanes == 0 or opts.n_lanes > QSA_MAX_TREE_LANES) return error.InvalidShape;
    if (opts.n_splits == 0 or opts.hq == 0 or opts.total_q == 0) return error.InvalidShape;
    if (opts.d_head == 0 or (opts.d_head % 32) != 0 or opts.d_head > QSA_MAX_HEAD_DIM) return error.InvalidShape;
    const metaf = facts.get(.meta) orelse return error.InvalidShape;
    const min_meta: u64 = 8 + @as(u64, opts.n_lanes) * 8;
    if (metaf.ndim != 1 or @as(u64, try op_contract.checkedPosDimU32(metaf.shape[0])) < min_meta) {
        return error.InvalidShape;
    }

    const q_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(opts.hq, opts.total_q), opts.d_head);
    const prows = try op_contract.checkedMulU64(try op_contract.checkedMulU64(opts.total_q, opts.hq), opts.n_splits);

    return .{
        .dims = opts,
        .elems = .init(.{
            .q = q_elems,
            .nk = 1,
            .nv = 1,
            .blk = 1,
            .meta = min_meta,
            .tk0 = 1,
            .tk1 = 1,
            .tk2 = 1,
            .tk3 = 1,
            .tk4 = 1,
            .tk5 = 1,
            .tk6 = 1,
            .tk7 = 1,
            .tk8 = 1,
            .tk9 = 1,
            .tv0 = 1,
            .tv1 = 1,
            .tv2 = 1,
            .tv3 = 1,
            .tv4 = 1,
            .tv5 = 1,
            .tv6 = 1,
            .tv7 = 1,
            .tv8 = 1,
            .tv9 = 1,
            .pacc = try op_contract.checkedMulU64(prows, opts.d_head),
            .pml = try op_contract.checkedMulU64(prows, 2),
        }),
    };
}

const TREE_RO_BF16: op_contract.ArgContract(Route) = .{
    .role = .buffer_ro,
    .required = true,
    .rank = op_contract.Rank.range(1, 4),
    .dtypes = op_contract.DTypeSet.only(.bfloat16),
    .dtype_as = null,
    .layout = .init(.{ .metal = .row_contiguous }),
    .extent = .at_least,
    .in_place_with = null,
};

pub const QSA_TREE_DECODE_BATCH_CONTRACT: op_contract.OpContract(
    QsaTreeDecodeBatchArg,
    Route,
    QsaTreeDecodeBatchOptions,
    QsaTreeDecodeBatchOptions,
) = .{
    .args = .init(.{
        .q = TREE_RO_BF16,
        .nk = TREE_RO_BF16,
        .nv = TREE_RO_BF16,
        .blk = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .meta = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .tk0 = TREE_RO_BF16,
        .tk1 = TREE_RO_BF16,
        .tk2 = TREE_RO_BF16,
        .tk3 = TREE_RO_BF16,
        .tk4 = TREE_RO_BF16,
        .tk5 = TREE_RO_BF16,
        .tk6 = TREE_RO_BF16,
        .tk7 = TREE_RO_BF16,
        .tk8 = TREE_RO_BF16,
        .tk9 = TREE_RO_BF16,
        .tv0 = TREE_RO_BF16,
        .tv1 = TREE_RO_BF16,
        .tv2 = TREE_RO_BF16,
        .tv3 = TREE_RO_BF16,
        .tv4 = TREE_RO_BF16,
        .tv5 = TREE_RO_BF16,
        .tv6 = TREE_RO_BF16,
        .tv7 = TREE_RO_BF16,
        .tv8 = TREE_RO_BF16,
        .tv9 = TREE_RO_BF16,
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.range(1, 4), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{fusion_gen.qsa_tree_decode_batch_bf16_metal_fn} }),
    .dims = qsaTreeDecodeBatchDims,
};

pub fn encodeQsaTreeDecodeBatch(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    bufs: QsaTreeDecodeBatchBuffers,
    opts: QsaTreeDecodeBatchOptions,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(QsaTreeDecodeBatchArg) = .init(.{
        .q = bufs.q.facts(),
        .nk = bufs.nk.facts(),
        .nv = bufs.nv.facts(),
        .blk = bufs.blk.facts(),
        .meta = bufs.meta.facts(),
        .tk0 = bufs.tk[0].facts(),
        .tk1 = bufs.tk[1].facts(),
        .tk2 = bufs.tk[2].facts(),
        .tk3 = bufs.tk[3].facts(),
        .tk4 = bufs.tk[4].facts(),
        .tk5 = bufs.tk[5].facts(),
        .tk6 = bufs.tk[6].facts(),
        .tk7 = bufs.tk[7].facts(),
        .tk8 = bufs.tk[8].facts(),
        .tk9 = bufs.tk[9].facts(),
        .tv0 = bufs.tv[0].facts(),
        .tv1 = bufs.tv[1].facts(),
        .tv2 = bufs.tv[2].facts(),
        .tv3 = bufs.tv[3].facts(),
        .tv4 = bufs.tv[4].facts(),
        .tv5 = bufs.tv[5].facts(),
        .tv6 = bufs.tv[6].facts(),
        .tv7 = bufs.tv[7].facts(),
        .tv8 = bufs.tv[8].facts(),
        .tv9 = bufs.tv[9].facts(),
        .pacc = bufs.pacc.facts(),
        .pml = bufs.pml.facts(),
    });
    @setEvalBranchQuota(20_000);
    const v = try op_contract.validate(&QSA_TREE_DECODE_BATCH_CONTRACT, .metal, &facts, opts);
    const compiled = try compileAndValidatePipeline(dev, cache, .qsa_tree_decode_batch_bf16, false, .{
        .required_tg_threads = SIMD_WIDTH,
        .required_simdgroups = 1,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES,
    });
    const grid = [3]u32{ opts.n_splits, opts.hq, opts.total_q };
    const tg = [3]u32{ SIMD_WIDTH, 1, 1 };
    const root = graphs.graph_qsa_tree_decode_batch_bf16.single;
    comptime {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (abi.hasParamsBinding()) @compileError("qsa_tree_decode_batch_bf16 must elide params binding");
    }
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, compiled.pso);
    try enc.setTensorReadOnly(bufs.q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(bufs.nk, comptime bufSlot(root, "nk"));
    try enc.setTensorReadOnly(bufs.nv, comptime bufSlot(root, "nv"));
    try enc.setTensorReadOnly(bufs.blk, comptime bufSlot(root, "blk"));
    try enc.setTensorReadOnly(bufs.meta, comptime bufSlot(root, "meta"));
    try enc.setTensorReadOnly(bufs.tk[0], comptime bufSlot(root, "tk0"));
    try enc.setTensorReadOnly(bufs.tk[1], comptime bufSlot(root, "tk1"));
    try enc.setTensorReadOnly(bufs.tk[2], comptime bufSlot(root, "tk2"));
    try enc.setTensorReadOnly(bufs.tk[3], comptime bufSlot(root, "tk3"));
    try enc.setTensorReadOnly(bufs.tk[4], comptime bufSlot(root, "tk4"));
    try enc.setTensorReadOnly(bufs.tk[5], comptime bufSlot(root, "tk5"));
    try enc.setTensorReadOnly(bufs.tk[6], comptime bufSlot(root, "tk6"));
    try enc.setTensorReadOnly(bufs.tk[7], comptime bufSlot(root, "tk7"));
    try enc.setTensorReadOnly(bufs.tk[8], comptime bufSlot(root, "tk8"));
    try enc.setTensorReadOnly(bufs.tk[9], comptime bufSlot(root, "tk9"));
    try enc.setTensorReadOnly(bufs.tv[0], comptime bufSlot(root, "tv0"));
    try enc.setTensorReadOnly(bufs.tv[1], comptime bufSlot(root, "tv1"));
    try enc.setTensorReadOnly(bufs.tv[2], comptime bufSlot(root, "tv2"));
    try enc.setTensorReadOnly(bufs.tv[3], comptime bufSlot(root, "tv3"));
    try enc.setTensorReadOnly(bufs.tv[4], comptime bufSlot(root, "tv4"));
    try enc.setTensorReadOnly(bufs.tv[5], comptime bufSlot(root, "tv5"));
    try enc.setTensorReadOnly(bufs.tv[6], comptime bufSlot(root, "tv6"));
    try enc.setTensorReadOnly(bufs.tv[7], comptime bufSlot(root, "tv7"));
    try enc.setTensorReadOnly(bufs.tv[8], comptime bufSlot(root, "tv8"));
    try enc.setTensorReadOnly(bufs.tv[9], comptime bufSlot(root, "tv9"));
    try enc.setTensor(bufs.pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensor(bufs.pml, comptime bufSlot(root, "pml"));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .graph_id = .qsa_tree_decode_batch_bf16, .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

comptime {
    @setEvalBranchQuota(40_000);
    for (std.enums.values(NaxPrefillVariant)) |vr| {
        const c = naxPrefillContract(vr);
        op_contract.assertValidDecl(&c);
    }
    op_contract.assertValidDecl(&LANE_PARTIAL_CONTRACT);
    op_contract.assertValidDecl(&LANE_TAIL_CONTRACT);
    op_contract.assertValidDecl(&LANE_MERGE_CONTRACT);
    op_contract.assertValidDecl(&QSA_SCORE_BF16_CONTRACT);
    op_contract.assertValidDecl(&QSA_SELECT_TOPK_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_PREFILL_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_DECODE_PARTIAL_CONTRACT);
    op_contract.assertValidDecl(&QSA_GATHER_DECODE_MERGE_CONTRACT);
    op_contract.assertValidDecl(&QSA_TREE_DECODE_BATCH_CONTRACT);
}

test "attn bf16: occupancy gate, cfg packing, and zero-default contracts" {
    try validatePsoOccupancy(
        .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 8192 },
        .{ .required_tg_threads = 128, .required_simdgroups = 4, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES },
    );
    try std.testing.expectError(
        error.ThreadgroupSramExceeded,
        validatePsoOccupancy(
            .{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 20000 },
            .{ .required_tg_threads = 128, .required_simdgroups = 4, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES },
        ),
    );
    try std.testing.expectError(
        error.OccupancyFloorFailed,
        validatePsoOccupancy(
            .{ .max_total_threads_per_threadgroup = 64, .thread_execution_width = 32, .static_tg_memory_bytes = 0 },
            .{ .required_tg_threads = 128, .required_simdgroups = 4, .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_STD_BYTES },
        ),
    );

    const qf: op_contract.ArgFacts = .{
        .dtype = .bfloat16,
        .ndim = 4,
        .shape = .{ 1, 8, 100, 192, 0, 0, 0, 0 },
        .strides = .{ 8 * 100 * 192, 100 * 192, 192, 1, 0, 0, 0, 0 },
        .buffer_id = 1,
        .byte_offset = 0,
    };
    const kf: op_contract.ArgFacts = .{
        .dtype = .bfloat16,
        .ndim = 4,
        .shape = .{ 1, 2, 300, 192, 0, 0, 0, 0 },
        .strides = .{ 2 * 300 * 192, 300 * 192, 192, 1, 0, 0, 0, 0 },
        .buffer_id = 2,
        .byte_offset = 0,
    };
    const vf: op_contract.ArgFacts = .{
        .dtype = .bfloat16,
        .ndim = 4,
        .shape = .{ 1, 2, 300, 128, 0, 0, 0, 0 },
        .strides = .{ 2 * 300 * 128, 300 * 128, 128, 1, 0, 0, 0, 0 },
        .buffer_id = 3,
        .byte_offset = 0,
    };
    const plan = try planNaxPrefill(.dk192_wn1, qf, kf, vf, .{
        .scale = 1.0 / @sqrt(@as(f32, 192.0)),
        .window = 0,
        .causal = true,
        .has_sinks = false,
        .first_pass = true,
        .last_pass = true,
        .kb_begin = 0,
        .kb_end = 10,
    });
    try std.testing.expectEqual([3]u32{ 2, 8, 1 }, plan.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, plan.tg);
    try std.testing.expectEqual(@as(i32, 4), plan.cfg.gqa_factor);
    try std.testing.expectEqual(@as(i32, 200), plan.cfg.q_len_off);
    try std.testing.expectEqual(@as(i32, 36), plan.cfg.q_len_rem);
    try std.testing.expectEqual(@as(i32, 12), plan.cfg.k_len_rem);
}
