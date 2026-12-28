// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver Metal 4.0 OpContract dispatcher for MLX-exact two-launch oQ4e
//! MoE decode (`groups/nax_bf16/`):
//!   - Launch 1 (`encodeGateUp`): routed Q4-G64 gate+up+SwiGLU + optional folded Q8-G128
//!     shared gate+up+SwiGLU + optional folded Q8-G64 or BF16-split8 `shared_expert_gate`.
//!   - Launch 2 (`encodeDownCombine`): routed Q4-G64 down + optional folded Q8-G128 shared
//!     down + exact MLX `col_reduce_small` weighted sum + `sigmoid(gate) * shared`.
//!   - Supports `M = 1..16` rows with strict 0-ULP row invariance (`RPS = 2` at `M = 1`,
//!     `RPS = 4` at `M = 2..16`), zero runtime JIT (`allServedBundles()`), and `.mlx_safe`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const graphs = @import("moe_decode_graphs.zig");

const op_contract = qs.op_contract;
const Tensor = qs.Tensor;

pub const MAX_ROWS: u32 = graphs.MOE_DEC_MAX_ROWS;
pub const SUPPORTED_TOPK: u32 = graphs.MOE_DEC_TOPK;
pub const GU_NSG: u32 = graphs.MOE_DEC_GU_NSG;
pub const GU_RPS: u32 = graphs.MOE_DEC_GU_RPS;
pub const GU_ROWS: u32 = graphs.MOE_DEC_GU_ROWS;

pub const MoeDecodeGateUpParams = graphs.MoeDecodeGateUpParams;
pub const MoeDecodeDownParams = graphs.MoeDecodeDownParams;

pub const Route = enum(u8) { metal };

pub const DispatchError = error{
    UnsupportedOperation,
    UnsupportedComposition,
    InvalidShape,
    InvalidDType,
    UnalignedBuffer,
    BufferTooSmall,
    AliasedOutput,
    InvalidKernelId,
    OccupancyFloorViolated,
} || op_contract.Error || qs.Error;

pub const AffineWeight = struct {
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
};

pub const SharedGateUpSpec = union(enum) {
    folded_q8g128_gate_q8g64: struct {
        shared_gate: AffineWeight,
        shared_up: AffineWeight,
        shared_expert_gate: AffineWeight,
    },
    folded_q8g128_gate_bf16: struct {
        shared_gate: AffineWeight,
        shared_up: AffineWeight,
        shared_expert_gate_bf16: Tensor,
    },
    external: void,
};

pub const SharedDownSpec = union(enum) {
    folded_q8g128: AffineWeight,
    external: struct {
        sh_in: Tensor,
        sg_logit: Tensor,
    },
};

pub const GateUpSpec = struct {
    x_in: Tensor, // [M, K] bf16
    rhs: Tensor, // [M * TOPK] or [M, TOPK] uint32
    routed_gu: AffineWeight, // [E, 2*NI, ...] Q4-G64
    shared: SharedGateUpSpec,
    y_out: Tensor, // [M, scratchStride(...)] bf16
    num_experts: u32,
    ni_dim: u32,
    ns_dim: u32,
    topk: u32,
};

pub const DownCombineSpec = struct {
    x_in: Tensor, // [M, scratchStride(...)] bf16 (Launch 1 output)
    rhs: Tensor, // [M * TOPK] or [M, TOPK] uint32
    scores: Tensor, // [M * TOPK] or [M, TOPK] bf16
    routed_dn: AffineWeight, // [E, N, ...] Q4-G64
    shared: SharedDownSpec,
    y_out: Tensor, // [M, N] bf16
    num_experts: u32,
    ni_dim: u32,
    ns_dim: u32,
    topk: u32,
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
    rps: u32,
};

/// Row width (in BF16 elements) of the Launch-1 -> Launch-2 intermediate tensor `h [M, stride]`.
pub fn scratchStride(topk: u32, ni_dim: u32, ns_dim: u32, folded: bool) u32 {
    return if (folded) topk * ni_dim + ns_dim + 1 else topk * ni_dim;
}

/// Minimum row count `M` at which Launch-1 GateUp switches from the lean single-row PSO
/// (`MlxAffineMoeDecodeGateUpCore`) to the 4-row weight-amortized shared PSO
/// (`MlxAffineMoeDecodeGateUpM4Core`). Locked by the M5 Ultra `M=2,3,4,5,6,8,16`
/// PairedGate sweep (`7/7` PASS, controls `0.00%`: `m2 -7.39%`, `m3 -4.84%` on lean single-row
/// vs `-1.50%` on 4-row; `m4 -3.15%`, `m5 -1.70%`, `m6 -3.41%`, `m8 -1.63%`, `m16 -3.42%`).
pub const MULTI_ROW_SHARED_MIN_M: u32 = 4;

/// Single-owner border policy driving Launch-1 GateUp PSO selection, grid geometry,
/// and AOT served-bundle prewarm (`allServedBundles()`).
pub fn useMultiRowSharedM4(m_rows: u32) bool {
    return m_rows >= MULTI_ROW_SHARED_MIN_M;
}

/// Down rows per simdgroup (`2` for single-token decode, `4` for multi-row verify windows).
pub fn downRowsPerSimdgroup(m: u32) u32 {
    return if (m == 1) 2 else 4;
}

fn bundleFor(comptime id: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = @field(gen, id ++ "_metal_fn"),
        .msl_source = @field(gen, id ++ "_metal_msl"),
        .math_mode = @field(gen, id ++ "_metal_math_mode"),
    };
}

pub const bundle_gu_q8g128_g_q8g64 = bundleFor("nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16");
pub const bundle_gu_q8g128_g_q8g64_m4 = bundleFor("nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16");
pub const bundle_gu_q8g128_g_bf16 = bundleFor("nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16");
pub const bundle_gu_q8g128_g_bf16_m4 = bundleFor("nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16");
pub const bundle_gu_routed = bundleFor("nax_bf16_moe_dec_gu_q4g64_routed_bf16");
pub const bundle_dn_fast_sh_rps2 = bundleFor("nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16");
pub const bundle_dn_fast_sh_rps4 = bundleFor("nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16");
pub const bundle_dn_fast_ext_rps2 = bundleFor("nax_bf16_moe_dec_dn_q4g64_fast_ext_rps2_bf16");
pub const bundle_dn_fast_ext_rps4 = bundleFor("nax_bf16_moe_dec_dn_q4g64_fast_ext_rps4_bf16");
pub const bundle_dn_gen_sh_rps2 = bundleFor("nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16");
pub const bundle_dn_gen_sh_rps4 = bundleFor("nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16");

/// All 11 AOT-precompiled KGDAG bundles for MLX-exact oQ4e MoE decode (`rt_jit == 0`),
/// including both `< MULTI_ROW_SHARED_MIN_M` and `>= MULTI_ROW_SHARED_MIN_M` Launch-1 PSOs.
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            bundle_gu_q8g128_g_q8g64,
            bundle_gu_q8g128_g_q8g64_m4,
            bundle_gu_q8g128_g_bf16,
            bundle_gu_q8g128_g_bf16_m4,
            bundle_gu_routed,
            bundle_dn_fast_sh_rps2,
            bundle_dn_fast_sh_rps4,
            bundle_dn_fast_ext_rps2,
            bundle_dn_fast_ext_rps4,
            bundle_dn_gen_sh_rps2,
            bundle_dn_gen_sh_rps4,
        };
    };
    return &S.list;
}

fn optBufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) ?u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        break :blk null;
    };
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime optBufSlot(root, name) orelse @compileError("missing moe_decode buffer slot: " ++ name);
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

fn checkAlign(t: Tensor, align_bytes: usize) DispatchError!void {
    if ((t.byteOffset() % align_bytes) != 0) return error.UnalignedBuffer;
}

fn checkNoAlias(out_t: Tensor, out_bytes: usize, inputs: []const ?Tensor) DispatchError!void {
    const o_lo = out_t.byteOffset();
    const o_hi = o_lo + out_bytes;
    for (inputs) |opt_inp| {
        const inp = opt_inp orelse continue;
        if (inp.mtlBuf() == out_t.mtlBuf()) {
            const i_lo = inp.byteOffset();
            const i_hi = i_lo + inp.nbytes();
            if (o_lo < i_hi and i_lo < o_hi) return error.AliasedOutput;
        }
    }
}

fn validateStackedTensor(
    f: op_contract.ArgFacts,
    expected_dt: qs.types.DType,
    e: u64,
    d1: u64,
    d2: u64,
) op_contract.Error!u64 {
    if (f.dtype != expected_dt) return error.InvalidDType;
    const e_d1 = try op_contract.checkedMulU64(e, d1);
    const total = try op_contract.checkedMulU64(e_d1, d2);
    if (f.ndim == 3) {
        const s0 = try op_contract.checkedPosDimU32(f.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(f.shape[1]);
        const s2 = try op_contract.checkedPosDimU32(f.shape[2]);
        if (@as(u64, s0) != e or @as(u64, s1) != d1 or @as(u64, s2) != d2) return error.InvalidShape;
        return total;
    }
    if (f.ndim == 2) {
        const s0 = try op_contract.checkedPosDimU32(f.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(f.shape[1]);
        if (@as(u64, s0) != e_d1 or @as(u64, s1) != d2) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn validateMatrix2d(
    f: op_contract.ArgFacts,
    expected_dt: qs.types.DType,
    rows: u64,
    cols: u64,
) op_contract.Error!u64 {
    if (f.dtype != expected_dt) return error.InvalidDType;
    const total = try op_contract.checkedMulU64(rows, cols);
    if (f.ndim == 2) {
        const s0 = try op_contract.checkedPosDimU32(f.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(f.shape[1]);
        if (@as(u64, s0) != rows or @as(u64, s1) != cols) return error.InvalidShape;
        return total;
    }
    if (rows == 1 and f.ndim == 1) {
        const s0 = try op_contract.checkedPosDimU32(f.shape[0]);
        if (@as(u64, s0) != cols) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn validatePairVector(f: op_contract.ArgFacts, expected_dt: qs.types.DType, m: u32, topk: u32) op_contract.Error!u64 {
    if (f.dtype != expected_dt) return error.InvalidDType;
    const total = try op_contract.checkedMulU64(m, topk);
    if (f.ndim == 1) {
        const s0 = try op_contract.checkedPosDimU32(f.shape[0]);
        if (@as(u64, s0) != total) return error.InvalidShape;
        return total;
    }
    if (f.ndim == 2) {
        const s0 = try op_contract.checkedPosDimU32(f.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(f.shape[1]);
        if (s0 != m or s1 != topk) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn roArgOpt(comptime required: bool, comptime rank: op_contract.Rank, comptime dts: op_contract.DTypeSet) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_ro,
        .required = required,
        .rank = rank,
        .dtypes = dts,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dt: op_contract.DType) op_contract.ArgContract(Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = op_contract.DTypeSet.only(dt),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

// ── Launch 1 Contract & Dispatch ──

pub const GateUpVariant = enum(u8) {
    folded_q8g128_gate_q8g64,
    folded_q8g128_gate_q8g64_m4,
    folded_q8g128_gate_bf16,
    folded_q8g128_gate_bf16_m4,
    routed_only,
};

const GateUpSharedMode = enum(u8) {
    folded_q8g128_gate_q8g64,
    folded_q8g128_gate_bf16,
    routed_only,
};

pub const GateUpArg = enum(u8) {
    x_in,
    rhs,
    w_q,
    w_scales,
    w_biases,
    sg_w_q,
    sg_w_scales,
    sg_w_biases,
    su_w_q,
    su_w_scales,
    su_w_biases,
    g_w_q,
    g_w_scales,
    g_w_biases,
    g_w,
    y_out,
};

const GateUpScalars = struct {
    shared_mode: GateUpSharedMode,
    num_experts: u32,
    ni_dim: u32,
    ns_dim: u32,
    topk: u32,
};

const GateUpDims = struct {
    m: u32,
    k: u32,
    ni: u32,
    ns: u32,
    topk: u32,
    num_experts: u32,
    variant: GateUpVariant,
    total_blocks: u32,
    grid_y: u32,
};

fn gateUpVariantFromMode(mode: GateUpSharedMode, m_rows: u32) GateUpVariant {
    const m4 = useMultiRowSharedM4(m_rows);
    return switch (mode) {
        .folded_q8g128_gate_q8g64 => if (m4) .folded_q8g128_gate_q8g64_m4 else .folded_q8g128_gate_q8g64,
        .folded_q8g128_gate_bf16 => if (m4) .folded_q8g128_gate_bf16_m4 else .folded_q8g128_gate_bf16,
        .routed_only => .routed_only,
    };
}

pub fn gateUpVariantOf(shared: SharedGateUpSpec, m_rows: u32) GateUpVariant {
    const mode: GateUpSharedMode = switch (shared) {
        .folded_q8g128_gate_q8g64 => .folded_q8g128_gate_q8g64,
        .folded_q8g128_gate_bf16 => .folded_q8g128_gate_bf16,
        .external => .routed_only,
    };
    return gateUpVariantFromMode(mode, m_rows);
}

fn validateGateUpDims(
    facts: *const op_contract.Facts(GateUpArg),
    s: GateUpScalars,
) op_contract.Error!op_contract.Need(GateUpArg, GateUpDims) {
    if (s.num_experts == 0 or s.ni_dim == 0 or s.topk != SUPPORTED_TOPK) return error.InvalidShape;
    if ((s.ni_dim % 8) != 0) return error.InvalidShape;

    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const rf = facts.get(.rhs) orelse return error.InvalidShape;
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const wsf = facts.get(.w_scales) orelse return error.InvalidShape;
    const wbf = facts.get(.w_biases) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m == 0 or m > MAX_ROWS) return error.InvalidShape;
    // Routed Q4-G64 gate_up uses qmv_fast -> K must be a multiple of 512.
    if (k < 512 or (k % 512) != 0) return error.InvalidShape;

    const folded = s.shared_mode != .routed_only;
    if (folded) {
        if (s.ns_dim == 0 or (s.ns_dim % GU_ROWS) != 0) return error.InvalidShape;
    }
    if (s.shared_mode == .folded_q8g128_gate_bf16) {
        // Dense BF16 split-8 gemv_t requires K % 1024 == 0 (exact MLX dispatch rule).
        if ((k % 1024) != 0) return error.InvalidShape;
    }

    const expected_y_cols = scratchStride(s.topk, s.ni_dim, s.ns_dim, folded);
    const y_m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const y_cols = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (y_m != m or y_cols != expected_y_cols) return error.InvalidShape;

    const rhs_elems = try validatePairVector(rf, .uint32, m, s.topk);
    const wq_elems = try validateStackedTensor(wqf, .uint32, s.num_experts, 2 * @as(u64, s.ni_dim), k / 8);
    const ws_elems = try validateStackedTensor(wsf, .bfloat16, s.num_experts, 2 * @as(u64, s.ni_dim), k / 64);
    const wb_elems = try validateStackedTensor(wbf, .bfloat16, s.num_experts, 2 * @as(u64, s.ni_dim), k / 64);

    var elems: std.enums.EnumArray(GateUpArg, u64) = .initFill(0);
    elems.set(.x_in, try op_contract.checkedMulU64(m, k));
    elems.set(.rhs, rhs_elems);
    elems.set(.w_q, wq_elems);
    elems.set(.w_scales, ws_elems);
    elems.set(.w_biases, wb_elems);
    elems.set(.y_out, try op_contract.checkedMulU64(m, expected_y_cols));

    switch (s.shared_mode) {
        .folded_q8g128_gate_q8g64 => {
            if (facts.get(.g_w) != null) return error.InvalidShape;
            elems.set(.sg_w_q, try validateMatrix2d(facts.get(.sg_w_q) orelse return error.InvalidShape, .uint32, s.ns_dim, k / 4));
            elems.set(.sg_w_scales, try validateMatrix2d(facts.get(.sg_w_scales) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.sg_w_biases, try validateMatrix2d(facts.get(.sg_w_biases) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.su_w_q, try validateMatrix2d(facts.get(.su_w_q) orelse return error.InvalidShape, .uint32, s.ns_dim, k / 4));
            elems.set(.su_w_scales, try validateMatrix2d(facts.get(.su_w_scales) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.su_w_biases, try validateMatrix2d(facts.get(.su_w_biases) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.g_w_q, try validateMatrix2d(facts.get(.g_w_q) orelse return error.InvalidShape, .uint32, 1, k / 4));
            elems.set(.g_w_scales, try validateMatrix2d(facts.get(.g_w_scales) orelse return error.InvalidShape, .bfloat16, 1, k / 64));
            elems.set(.g_w_biases, try validateMatrix2d(facts.get(.g_w_biases) orelse return error.InvalidShape, .bfloat16, 1, k / 64));
        },
        .folded_q8g128_gate_bf16 => {
            if (facts.get(.g_w_q) != null or facts.get(.g_w_scales) != null or facts.get(.g_w_biases) != null) return error.InvalidShape;
            elems.set(.sg_w_q, try validateMatrix2d(facts.get(.sg_w_q) orelse return error.InvalidShape, .uint32, s.ns_dim, k / 4));
            elems.set(.sg_w_scales, try validateMatrix2d(facts.get(.sg_w_scales) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.sg_w_biases, try validateMatrix2d(facts.get(.sg_w_biases) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.su_w_q, try validateMatrix2d(facts.get(.su_w_q) orelse return error.InvalidShape, .uint32, s.ns_dim, k / 4));
            elems.set(.su_w_scales, try validateMatrix2d(facts.get(.su_w_scales) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.su_w_biases, try validateMatrix2d(facts.get(.su_w_biases) orelse return error.InvalidShape, .bfloat16, s.ns_dim, k / 128));
            elems.set(.g_w, try validateMatrix2d(facts.get(.g_w) orelse return error.InvalidShape, .bfloat16, 1, k));
        },
        .routed_only => {
            if (facts.get(.sg_w_q) != null or facts.get(.su_w_q) != null or facts.get(.g_w_q) != null or facts.get(.g_w) != null) {
                return error.InvalidShape;
            }
        },
    }

    const routed_blocks: u32 = (s.topk * s.ni_dim) / GU_ROWS;
    const shared_blocks: u32 = if (folded) (1 + s.ns_dim / GU_ROWS) else 0;
    const total_blocks: u32 = routed_blocks + shared_blocks;
    const use_m4 = folded and useMultiRowSharedM4(m);
    const grid_y: u32 = if (use_m4)
        shared_blocks * ((m + 3) / 4) + routed_blocks * m
    else
        total_blocks * m;
    return .{
        .dims = .{
            .m = m,
            .k = k,
            .ni = s.ni_dim,
            .ns = if (folded) s.ns_dim else 0,
            .topk = s.topk,
            .num_experts = s.num_experts,
            .variant = gateUpVariantFromMode(s.shared_mode, m),
            .total_blocks = total_blocks,
            .grid_y = grid_y,
        },
        .elems = elems,
    };
}

const GATE_UP_CONTRACT: op_contract.OpContract(GateUpArg, Route, GateUpScalars, GateUpDims) = .{
    .args = .init(.{
        .x_in = roArgOpt(true, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .rhs = roArgOpt(true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.uint32)),
        .w_q = roArgOpt(true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.uint32)),
        .w_scales = roArgOpt(true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .w_biases = roArgOpt(true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .sg_w_q = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint32)),
        .sg_w_scales = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .sg_w_biases = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .su_w_q = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint32)),
        .su_w_scales = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .su_w_biases = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .g_w_q = roArgOpt(false, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.uint32)),
        .g_w_scales = roArgOpt(false, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .g_w_biases = roArgOpt(false, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .g_w = roArgOpt(false, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .y_out = woArg(op_contract.Rank.exact(2), .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16_metal_fn,
        gen.nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16_metal_fn,
        gen.nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16_metal_fn,
        gen.nax_bf16_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16_metal_fn,
        gen.nax_bf16_moe_dec_gu_q4g64_routed_bf16_metal_fn,
    } }),
    .dims = validateGateUpDims,
};

pub fn gateUpBundle(variant: GateUpVariant) qs.KernelBundle {
    return switch (variant) {
        .folded_q8g128_gate_q8g64 => bundle_gu_q8g128_g_q8g64,
        .folded_q8g128_gate_q8g64_m4 => bundle_gu_q8g128_g_q8g64_m4,
        .folded_q8g128_gate_bf16 => bundle_gu_q8g128_g_bf16,
        .folded_q8g128_gate_bf16_m4 => bundle_gu_q8g128_g_bf16_m4,
        .routed_only => bundle_gu_routed,
    };
}

fn gateUpSharedModeOf(shared: SharedGateUpSpec) GateUpSharedMode {
    return switch (shared) {
        .folded_q8g128_gate_q8g64 => .folded_q8g128_gate_q8g64,
        .folded_q8g128_gate_bf16 => .folded_q8g128_gate_bf16,
        .external => .routed_only,
    };
}

fn encodeGateUpRoot(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(Route, GateUpDims),
    pso: qs.Pipeline,
    spec: GateUpSpec,
) DispatchError!DispatchResult {
    if (pso.simd_width != 32 or pso.max_tg_threads < GU_NSG * 32) return error.OccupancyFloorViolated;
    const p: MoeDecodeGateUpParams = .{
        .m_dim = v.dims.m,
        .k_dim = v.dims.k,
        .ni_dim = v.dims.ni,
        .ns_dim = v.dims.ns,
        .topk = v.dims.topk,
        .num_experts = v.dims.num_experts,
    };
    const grid: [3]u32 = .{ 1, v.dims.grid_y, 1 };
    const tg: [3]u32 = .{ 32, GU_NSG, 1 };
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.rhs, comptime bufSlot(root, "rhs"));
    try enc.setTensorReadOnly(spec.routed_gu.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.routed_gu.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(spec.routed_gu.biases, comptime bufSlot(root, "w_biases"));
    switch (spec.shared) {
        .folded_q8g128_gate_q8g64 => |sh| {
            if (comptime optBufSlot(root, "sg_w_q")) |sl| try enc.setTensorReadOnly(sh.shared_gate.w_q, sl);
            if (comptime optBufSlot(root, "sg_w_scales")) |sl| try enc.setTensorReadOnly(sh.shared_gate.scales, sl);
            if (comptime optBufSlot(root, "sg_w_biases")) |sl| try enc.setTensorReadOnly(sh.shared_gate.biases, sl);
            if (comptime optBufSlot(root, "su_w_q")) |sl| try enc.setTensorReadOnly(sh.shared_up.w_q, sl);
            if (comptime optBufSlot(root, "su_w_scales")) |sl| try enc.setTensorReadOnly(sh.shared_up.scales, sl);
            if (comptime optBufSlot(root, "su_w_biases")) |sl| try enc.setTensorReadOnly(sh.shared_up.biases, sl);
            if (comptime optBufSlot(root, "g_w_q")) |sl| try enc.setTensorReadOnly(sh.shared_expert_gate.w_q, sl);
            if (comptime optBufSlot(root, "g_w_scales")) |sl| try enc.setTensorReadOnly(sh.shared_expert_gate.scales, sl);
            if (comptime optBufSlot(root, "g_w_biases")) |sl| try enc.setTensorReadOnly(sh.shared_expert_gate.biases, sl);
        },
        .folded_q8g128_gate_bf16 => |sh| {
            if (comptime optBufSlot(root, "sg_w_q")) |sl| try enc.setTensorReadOnly(sh.shared_gate.w_q, sl);
            if (comptime optBufSlot(root, "sg_w_scales")) |sl| try enc.setTensorReadOnly(sh.shared_gate.scales, sl);
            if (comptime optBufSlot(root, "sg_w_biases")) |sl| try enc.setTensorReadOnly(sh.shared_gate.biases, sl);
            if (comptime optBufSlot(root, "su_w_q")) |sl| try enc.setTensorReadOnly(sh.shared_up.w_q, sl);
            if (comptime optBufSlot(root, "su_w_scales")) |sl| try enc.setTensorReadOnly(sh.shared_up.scales, sl);
            if (comptime optBufSlot(root, "su_w_biases")) |sl| try enc.setTensorReadOnly(sh.shared_up.biases, sl);
            if (comptime optBufSlot(root, "g_w")) |sl| try enc.setTensorReadOnly(sh.shared_expert_gate_bf16, sl);
        },
        .external => {},
    }
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDecodeGateUpParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .rps = GU_RPS };
}

fn validateGateUpSpec(spec: GateUpSpec) DispatchError!op_contract.Validated(Route, GateUpDims) {
    const shared_mode = gateUpSharedModeOf(spec.shared);
    var facts: op_contract.Facts(GateUpArg) = .initFill(null);
    facts.set(.x_in, spec.x_in.facts());
    facts.set(.rhs, spec.rhs.facts());
    facts.set(.w_q, spec.routed_gu.w_q.facts());
    facts.set(.w_scales, spec.routed_gu.scales.facts());
    facts.set(.w_biases, spec.routed_gu.biases.facts());
    facts.set(.y_out, spec.y_out.facts());
    switch (spec.shared) {
        .folded_q8g128_gate_q8g64 => |sh| {
            facts.set(.sg_w_q, sh.shared_gate.w_q.facts());
            facts.set(.sg_w_scales, sh.shared_gate.scales.facts());
            facts.set(.sg_w_biases, sh.shared_gate.biases.facts());
            facts.set(.su_w_q, sh.shared_up.w_q.facts());
            facts.set(.su_w_scales, sh.shared_up.scales.facts());
            facts.set(.su_w_biases, sh.shared_up.biases.facts());
            facts.set(.g_w_q, sh.shared_expert_gate.w_q.facts());
            facts.set(.g_w_scales, sh.shared_expert_gate.scales.facts());
            facts.set(.g_w_biases, sh.shared_expert_gate.biases.facts());
            try checkNoAlias(spec.y_out, spec.y_out.nbytes(), &.{
                spec.x_in,                 spec.rhs,                  spec.routed_gu.w_q,
                spec.routed_gu.scales,     spec.routed_gu.biases,     sh.shared_gate.w_q,
                sh.shared_gate.scales,     sh.shared_gate.biases,     sh.shared_up.w_q,
                sh.shared_up.scales,       sh.shared_up.biases,       sh.shared_expert_gate.w_q,
                sh.shared_expert_gate.scales, sh.shared_expert_gate.biases,
            });
        },
        .folded_q8g128_gate_bf16 => |sh| {
            facts.set(.sg_w_q, sh.shared_gate.w_q.facts());
            facts.set(.sg_w_scales, sh.shared_gate.scales.facts());
            facts.set(.sg_w_biases, sh.shared_gate.biases.facts());
            facts.set(.su_w_q, sh.shared_up.w_q.facts());
            facts.set(.su_w_scales, sh.shared_up.scales.facts());
            facts.set(.su_w_biases, sh.shared_up.biases.facts());
            facts.set(.g_w, sh.shared_expert_gate_bf16.facts());
            try checkNoAlias(spec.y_out, spec.y_out.nbytes(), &.{
                spec.x_in,             spec.rhs,              spec.routed_gu.w_q,
                spec.routed_gu.scales, spec.routed_gu.biases, sh.shared_gate.w_q,
                sh.shared_gate.scales, sh.shared_gate.biases, sh.shared_up.w_q,
                sh.shared_up.scales,   sh.shared_up.biases,   sh.shared_expert_gate_bf16,
            });
        },
        .external => {
            try checkNoAlias(spec.y_out, spec.y_out.nbytes(), &.{
                spec.x_in, spec.rhs, spec.routed_gu.w_q, spec.routed_gu.scales, spec.routed_gu.biases,
            });
        },
    }
    const v = try op_contract.validate(&GATE_UP_CONTRACT, .metal, &facts, .{
        .shared_mode = shared_mode,
        .num_experts = spec.num_experts,
        .ni_dim = spec.ni_dim,
        .ns_dim = spec.ns_dim,
        .topk = spec.topk,
    });
    // Fail-closed vector-load byte-offset alignment checks matching `MlxAffineMoeDecodeGateUpCore`
    // and `MlxAffineLoaderImpl` (`K >= 512 && K % 512 == 0` guarantees 16B/8B row strides for M > 1):
    //   - `x_in`: 16B (`uint4` in `qmv_load_vector<VPT, true>`, `vec<bfloat,4>` in `Bf16Split8GateLoader`)
    //   - `w_q`, `sg_w_q`, `su_w_q`, `g_w_q`: 8B (`uint2` in `qmv_qdot` / `qmv_qdot_m4`)
    //   - `g_w`: 8B (`vec<bfloat,4>` in `Bf16Split8GateLoader`)
    //   - `rhs`: 4B; `scales`/`biases`/`y_out`: 2B (scalar loads/stores)
    try checkAlign(spec.x_in, 16);
    try checkAlign(spec.rhs, 4);
    try checkAlign(spec.routed_gu.w_q, 8);
    try checkAlign(spec.routed_gu.scales, 2);
    try checkAlign(spec.routed_gu.biases, 2);
    try checkAlign(spec.y_out, 2);
    switch (spec.shared) {
        .folded_q8g128_gate_q8g64 => |sh| {
            try checkAlign(sh.shared_gate.w_q, 8);
            try checkAlign(sh.shared_gate.scales, 2);
            try checkAlign(sh.shared_gate.biases, 2);
            try checkAlign(sh.shared_up.w_q, 8);
            try checkAlign(sh.shared_up.scales, 2);
            try checkAlign(sh.shared_up.biases, 2);
            try checkAlign(sh.shared_expert_gate.w_q, 8);
            try checkAlign(sh.shared_expert_gate.scales, 2);
            try checkAlign(sh.shared_expert_gate.biases, 2);
        },
        .folded_q8g128_gate_bf16 => |sh| {
            try checkAlign(sh.shared_gate.w_q, 8);
            try checkAlign(sh.shared_gate.scales, 2);
            try checkAlign(sh.shared_gate.biases, 2);
            try checkAlign(sh.shared_up.w_q, 8);
            try checkAlign(sh.shared_up.scales, 2);
            try checkAlign(sh.shared_up.biases, 2);
            try checkAlign(sh.shared_expert_gate_bf16, 8);
        },
        .external => {},
    }
    return v;
}

pub fn encodeGateUpWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: GateUpSpec,
) DispatchError!DispatchResult {
    const v = try validateGateUpSpec(spec);
    const expected_fn = gateUpBundle(v.dims.variant).fn_name_z;
    if (pso.kernel_id != op_contract.kernelId(expected_fn)) return error.InvalidKernelId;
    return switch (v.dims.variant) {
        .folded_q8g128_gate_q8g64 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16.single, enc, v, pso, spec),
        .folded_q8g128_gate_q8g64_m4 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16.single, enc, v, pso, spec),
        .folded_q8g128_gate_bf16 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16.single, enc, v, pso, spec),
        .folded_q8g128_gate_bf16_m4 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16.single, enc, v, pso, spec),
        .routed_only => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_routed_bf16.single, enc, v, pso, spec),
    };
}

pub fn encodeGateUp(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: GateUpSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try validateGateUpSpec(spec);
    const pso = try cache.getOrCompileBundle(dev, gateUpBundle(v.dims.variant));
    return switch (v.dims.variant) {
        .folded_q8g128_gate_q8g64 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16.single, enc, v, pso, spec),
        .folded_q8g128_gate_q8g64_m4 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16.single, enc, v, pso, spec),
        .folded_q8g128_gate_bf16 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_bf16.single, enc, v, pso, spec),
        .folded_q8g128_gate_bf16_m4 => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16.single, enc, v, pso, spec),
        .routed_only => encodeGateUpRoot(graphs.graph_moe_dec_gu_q4g64_routed_bf16.single, enc, v, pso, spec),
    };
}

// ── Launch 2 Contract & Dispatch ──

pub const DownVariant = enum(u8) {
    fast_folded_rps2,
    fast_folded_rps4,
    fast_external_rps2,
    fast_external_rps4,
    gen_folded_rps2,
    gen_folded_rps4,
};

pub const DownArg = enum(u8) {
    x_in,
    rhs,
    scores,
    w_q,
    w_scales,
    w_biases,
    sd_w_q,
    sd_w_scales,
    sd_w_biases,
    sh_in,
    sg_logit,
    y_out,
};

const DownScalars = struct {
    folded: bool,
    num_experts: u32,
    ni_dim: u32,
    ns_dim: u32,
    topk: u32,
};

const DownDims = struct {
    m: u32,
    k: u32,
    ks: u32,
    n: u32,
    num_experts: u32,
    variant: DownVariant,
    rps: u32,
    npart: u32,
};

fn validateDownDims(
    facts: *const op_contract.Facts(DownArg),
    s: DownScalars,
) op_contract.Error!op_contract.Need(DownArg, DownDims) {
    if (s.num_experts == 0 or s.ni_dim == 0 or s.topk != SUPPORTED_TOPK) return error.InvalidShape;
    if ((s.ni_dim % 64) != 0) return error.InvalidShape;

    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const rf = facts.get(.rhs) orelse return error.InvalidShape;
    const scf = facts.get(.scores) orelse return error.InvalidShape;
    const wqf = facts.get(.w_q) orelse return error.InvalidShape;
    const wsf = facts.get(.w_scales) orelse return error.InvalidShape;
    const wbf = facts.get(.w_biases) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const x_cols = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_m = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (m == 0 or m > MAX_ROWS or y_m != m) return error.InvalidShape;
    if (n == 0 or (n % 8) != 0) return error.InvalidShape;

    const routed_fast = (s.ni_dim % 512) == 0;
    if (!s.folded and !routed_fast) return error.InvalidShape;
    if (s.folded) {
        if (s.ns_dim < 256 or (s.ns_dim % 256) != 0) return error.InvalidShape;
    }

    const expected_x_cols = scratchStride(s.topk, s.ni_dim, s.ns_dim, s.folded);
    if (x_cols != expected_x_cols) return error.InvalidShape;

    const rhs_elems = try validatePairVector(rf, .uint32, m, s.topk);
    const sc_elems = try validatePairVector(scf, .bfloat16, m, s.topk);
    const wq_elems = try validateStackedTensor(wqf, .uint32, s.num_experts, n, s.ni_dim / 8);
    const ws_elems = try validateStackedTensor(wsf, .bfloat16, s.num_experts, n, s.ni_dim / 64);
    const wb_elems = try validateStackedTensor(wbf, .bfloat16, s.num_experts, n, s.ni_dim / 64);

    var elems: std.enums.EnumArray(DownArg, u64) = .initFill(0);
    elems.set(.x_in, try op_contract.checkedMulU64(m, x_cols));
    elems.set(.rhs, rhs_elems);
    elems.set(.scores, sc_elems);
    elems.set(.w_q, wq_elems);
    elems.set(.w_scales, ws_elems);
    elems.set(.w_biases, wb_elems);
    elems.set(.y_out, try op_contract.checkedMulU64(m, n));

    if (s.folded) {
        if (facts.get(.sh_in) != null or facts.get(.sg_logit) != null) return error.InvalidShape;
        elems.set(.sd_w_q, try validateMatrix2d(facts.get(.sd_w_q) orelse return error.InvalidShape, .uint32, n, s.ns_dim / 4));
        elems.set(.sd_w_scales, try validateMatrix2d(facts.get(.sd_w_scales) orelse return error.InvalidShape, .bfloat16, n, s.ns_dim / 128));
        elems.set(.sd_w_biases, try validateMatrix2d(facts.get(.sd_w_biases) orelse return error.InvalidShape, .bfloat16, n, s.ns_dim / 128));
    } else {
        if (facts.get(.sd_w_q) != null or facts.get(.sd_w_scales) != null or facts.get(.sd_w_biases) != null) return error.InvalidShape;
        elems.set(.sh_in, try validateMatrix2d(facts.get(.sh_in) orelse return error.InvalidShape, .bfloat16, m, n));
        const sgf = facts.get(.sg_logit) orelse return error.InvalidShape;
        if (sgf.dtype != .bfloat16) return error.InvalidDType;
        if (sgf.ndim == 1) {
            if (try op_contract.checkedPosDimU32(sgf.shape[0]) != m) return error.InvalidShape;
        } else if (sgf.ndim == 2) {
            if (try op_contract.checkedPosDimU32(sgf.shape[0]) != m or try op_contract.checkedPosDimU32(sgf.shape[1]) != 1) return error.InvalidShape;
        } else {
            return error.InvalidShape;
        }
        elems.set(.sg_logit, m);
    }

    const rps = downRowsPerSimdgroup(m);
    const variant: DownVariant = if (s.folded)
        (if (routed_fast)
            (if (rps == 2) .fast_folded_rps2 else .fast_folded_rps4)
        else
            (if (rps == 2) .gen_folded_rps2 else .gen_folded_rps4))
    else
        (if (rps == 2) .fast_external_rps2 else .fast_external_rps4);

    return .{
        .dims = .{
            .m = m,
            .k = s.ni_dim,
            .ks = if (s.folded) s.ns_dim else 0,
            .n = n,
            .num_experts = s.num_experts,
            .variant = variant,
            .rps = rps,
            .npart = if (s.folded) s.topk + 1 else s.topk,
        },
        .elems = elems,
    };
}

const DOWN_CONTRACT: op_contract.OpContract(DownArg, Route, DownScalars, DownDims) = .{
    .args = .init(.{
        .x_in = roArgOpt(true, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .rhs = roArgOpt(true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.uint32)),
        .scores = roArgOpt(true, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .w_q = roArgOpt(true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.uint32)),
        .w_scales = roArgOpt(true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .w_biases = roArgOpt(true, op_contract.Rank.range(2, 3), op_contract.DTypeSet.only(.bfloat16)),
        .sd_w_q = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.uint32)),
        .sd_w_scales = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .sd_w_biases = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .sh_in = roArgOpt(false, op_contract.Rank.exact(2), op_contract.DTypeSet.only(.bfloat16)),
        .sg_logit = roArgOpt(false, op_contract.Rank.range(1, 2), op_contract.DTypeSet.only(.bfloat16)),
        .y_out = woArg(op_contract.Rank.exact(2), .bfloat16),
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16_metal_fn,
        gen.nax_bf16_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16_metal_fn,
        gen.nax_bf16_moe_dec_dn_q4g64_fast_ext_rps2_bf16_metal_fn,
        gen.nax_bf16_moe_dec_dn_q4g64_fast_ext_rps4_bf16_metal_fn,
        gen.nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16_metal_fn,
        gen.nax_bf16_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16_metal_fn,
    } }),
    .dims = validateDownDims,
};

pub fn downBundle(variant: DownVariant) qs.KernelBundle {
    return switch (variant) {
        .fast_folded_rps2 => bundle_dn_fast_sh_rps2,
        .fast_folded_rps4 => bundle_dn_fast_sh_rps4,
        .fast_external_rps2 => bundle_dn_fast_ext_rps2,
        .fast_external_rps4 => bundle_dn_fast_ext_rps4,
        .gen_folded_rps2 => bundle_dn_gen_sh_rps2,
        .gen_folded_rps4 => bundle_dn_gen_sh_rps4,
    };
}

fn encodeDownRoot(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(Route, DownDims),
    pso: qs.Pipeline,
    spec: DownCombineSpec,
) DispatchError!DispatchResult {
    const req_threads = v.dims.npart * 32;
    if (pso.simd_width != 32 or pso.max_tg_threads < req_threads) return error.OccupancyFloorViolated;
    const p: MoeDecodeDownParams = .{
        .m_dim = v.dims.m,
        .k_dim = v.dims.k,
        .ks_dim = v.dims.ks,
        .n_dim = v.dims.n,
        .num_experts = v.dims.num_experts,
    };
    const grid: [3]u32 = .{ 1, (v.dims.n / v.dims.rps) * v.dims.m, 1 };
    const tg: [3]u32 = .{ 32, v.dims.npart, 1 };
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.rhs, comptime bufSlot(root, "rhs"));
    try enc.setTensorReadOnly(spec.scores, comptime bufSlot(root, "scores"));
    try enc.setTensorReadOnly(spec.routed_dn.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.routed_dn.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(spec.routed_dn.biases, comptime bufSlot(root, "w_biases"));
    switch (spec.shared) {
        .folded_q8g128 => |sd| {
            if (comptime optBufSlot(root, "sd_w_q")) |sl| try enc.setTensorReadOnly(sd.w_q, sl);
            if (comptime optBufSlot(root, "sd_w_scales")) |sl| try enc.setTensorReadOnly(sd.scales, sl);
            if (comptime optBufSlot(root, "sd_w_biases")) |sl| try enc.setTensorReadOnly(sd.biases, sl);
        },
        .external => |ext| {
            if (comptime optBufSlot(root, "sh_in")) |sl| try enc.setTensorReadOnly(ext.sh_in, sl);
            if (comptime optBufSlot(root, "sg_logit")) |sl| try enc.setTensorReadOnly(ext.sg_logit, sl);
        },
    }
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(MoeDecodeDownParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads, .rps = v.dims.rps };
}

fn validateDownSpec(spec: DownCombineSpec) DispatchError!op_contract.Validated(Route, DownDims) {
    const folded = spec.shared == .folded_q8g128;
    var facts: op_contract.Facts(DownArg) = .initFill(null);
    facts.set(.x_in, spec.x_in.facts());
    facts.set(.rhs, spec.rhs.facts());
    facts.set(.scores, spec.scores.facts());
    facts.set(.w_q, spec.routed_dn.w_q.facts());
    facts.set(.w_scales, spec.routed_dn.scales.facts());
    facts.set(.w_biases, spec.routed_dn.biases.facts());
    facts.set(.y_out, spec.y_out.facts());
    switch (spec.shared) {
        .folded_q8g128 => |sd| {
            facts.set(.sd_w_q, sd.w_q.facts());
            facts.set(.sd_w_scales, sd.scales.facts());
            facts.set(.sd_w_biases, sd.biases.facts());
            try checkNoAlias(spec.y_out, spec.y_out.nbytes(), &.{
                spec.x_in,             spec.rhs,              spec.scores,
                spec.routed_dn.w_q,    spec.routed_dn.scales, spec.routed_dn.biases,
                sd.w_q,                sd.scales,             sd.biases,
            });
        },
        .external => |ext| {
            facts.set(.sh_in, ext.sh_in.facts());
            facts.set(.sg_logit, ext.sg_logit.facts());
            try checkNoAlias(spec.y_out, spec.y_out.nbytes(), &.{
                spec.x_in,          spec.rhs,              spec.scores,
                spec.routed_dn.w_q, spec.routed_dn.scales, spec.routed_dn.biases,
                ext.sh_in,          ext.sg_logit,
            });
        },
    }
    const v = try op_contract.validate(&DOWN_CONTRACT, .metal, &facts, .{
        .folded = folded,
        .num_experts = spec.num_experts,
        .ni_dim = spec.ni_dim,
        .ns_dim = spec.ns_dim,
        .topk = spec.topk,
    });
    // Fail-closed vector-load byte-offset alignment checks matching `MlxAffineMoeDecodeDownCombineCore`:
    //   - `x_in`: 16B when `X_AL16 == true` (`!folded` or `M == 1` -> `uint4`; row/slot strides are
    //     multiples of 128B because `K % 64 == 0`), 2B when `folded && M > 1` (`packed_ushort4`).
    //   - `w_q`: 8B when `routed_fast` (`ni_dim % 512 == 0` -> `uint2`), 4B when `gen` (`uint`).
    //   - `sd_w_q`: 8B (`uint2`, `ns_dim % 256 == 0` guarantees 8B row stride).
    //   - `rhs`: 4B; `scores`/`scales`/`biases`/`sh_in`/`sg_logit`/`y_out`: 2B.
    const x_align: usize = if (!folded or v.dims.m == 1) 16 else 2;
    const wq_align: usize = if ((spec.ni_dim % 512) == 0) 8 else 4;
    try checkAlign(spec.x_in, x_align);
    try checkAlign(spec.rhs, 4);
    try checkAlign(spec.scores, 2);
    try checkAlign(spec.routed_dn.w_q, wq_align);
    try checkAlign(spec.routed_dn.scales, 2);
    try checkAlign(spec.routed_dn.biases, 2);
    try checkAlign(spec.y_out, 2);
    switch (spec.shared) {
        .folded_q8g128 => |sd| {
            try checkAlign(sd.w_q, 8);
            try checkAlign(sd.scales, 2);
            try checkAlign(sd.biases, 2);
        },
        .external => |ext| {
            try checkAlign(ext.sh_in, 2);
            try checkAlign(ext.sg_logit, 2);
        },
    }
    return v;
}

pub fn encodeDownCombineWithPso(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    spec: DownCombineSpec,
) DispatchError!DispatchResult {
    const v = try validateDownSpec(spec);
    const expected_fn = downBundle(v.dims.variant).fn_name_z;
    if (pso.kernel_id != op_contract.kernelId(expected_fn)) return error.InvalidKernelId;
    return switch (v.dims.variant) {
        .fast_folded_rps2 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16.single, enc, v, pso, spec),
        .fast_folded_rps4 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16.single, enc, v, pso, spec),
        .fast_external_rps2 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_ext_rps2_bf16.single, enc, v, pso, spec),
        .fast_external_rps4 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_ext_rps4_bf16.single, enc, v, pso, spec),
        .gen_folded_rps2 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16.single, enc, v, pso, spec),
        .gen_folded_rps4 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16.single, enc, v, pso, spec),
    };
}

pub fn encodeDownCombine(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: DownCombineSpec,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    const v = try validateDownSpec(spec);
    const pso = try cache.getOrCompileBundle(dev, downBundle(v.dims.variant));
    return switch (v.dims.variant) {
        .fast_folded_rps2 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16.single, enc, v, pso, spec),
        .fast_folded_rps4 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps4_bf16.single, enc, v, pso, spec),
        .fast_external_rps2 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_ext_rps2_bf16.single, enc, v, pso, spec),
        .fast_external_rps4 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_fast_ext_rps4_bf16.single, enc, v, pso, spec),
        .gen_folded_rps2 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps2_bf16.single, enc, v, pso, spec),
        .gen_folded_rps4 => encodeDownRoot(graphs.graph_moe_dec_dn_q4g64_gen_sh_q8g128_rps4_bf16.single, enc, v, pso, spec),
    };
}

// ── Comptime ABI Verification ──

comptime {
    @setEvalBranchQuota(200_000);
    op_contract.assertValidDecl(&GATE_UP_CONTRACT);
    op_contract.assertValidDecl(&DOWN_CONTRACT);
    const gu_abi = fusion.params.deriveRootAbiLayout(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_bf16.single, .metal);
    if (gu_abi.buffers.len != 15 or gu_abi.params_buffer_index != 15) @compileError("GateUp folded Q8-G64 ABI buffer count drifted");
    if (gu_abi.params_size != @sizeOf(MoeDecodeGateUpParams)) @compileError("MoeDecodeGateUpParams size mismatch");

    const gu_m4_abi = fusion.params.deriveRootAbiLayout(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_q8g64_m4_bf16.single, .metal);
    if (gu_m4_abi.buffers.len != 15 or gu_m4_abi.params_buffer_index != 15) @compileError("GateUp folded Q8-G64 m4 ABI buffer count drifted");
    if (gu_m4_abi.params_size != @sizeOf(MoeDecodeGateUpParams)) @compileError("MoeDecodeGateUpParams m4 size mismatch");

    const gu_bf16_m4_abi = fusion.params.deriveRootAbiLayout(graphs.graph_moe_dec_gu_q4g64_sh_q8g128_g_bf16_m4_bf16.single, .metal);
    if (gu_bf16_m4_abi.buffers.len != 13 or gu_bf16_m4_abi.params_buffer_index != 13) @compileError("GateUp folded BF16 m4 ABI buffer count drifted");
    if (gu_bf16_m4_abi.params_size != @sizeOf(MoeDecodeGateUpParams)) @compileError("MoeDecodeGateUpParams bf16 m4 size mismatch");

    const dn_abi = fusion.params.deriveRootAbiLayout(graphs.graph_moe_dec_dn_q4g64_fast_sh_q8g128_rps2_bf16.single, .metal);
    if (dn_abi.buffers.len != 10 or dn_abi.params_buffer_index != 10) @compileError("DownCombine folded ABI buffer count drifted");
    if (dn_abi.params_size != @sizeOf(MoeDecodeDownParams)) @compileError("MoeDecodeDownParams size mismatch");
}

// ── Host Contract Unit Tests ──

fn dummyTensorOff(buf_id: usize, byte_offset: usize, shape: []const i32, dt: qs.DType) Tensor {
    return Tensor.initContiguous(@ptrFromInt(buf_id * 0x10000), byte_offset, null, shape, dt) catch unreachable;
}

fn dummyTensor(buf_id: usize, shape: []const i32, dt: qs.DType) Tensor {
    return dummyTensorOff(buf_id, 0, shape, dt);
}

test "host: moe_decode_dispatch valid plans and fail-closed refusals (M=1..16)" {
    const E: u32 = 256;
    const H: u32 = 2048;
    const NI: u32 = 512;
    const NS: u32 = 512;
    const TOPK: u32 = 8;

    const w_gu_q = dummyTensor(1, &.{ @intCast(E), @intCast(2 * NI), @intCast(H / 8) }, .uint32);
    const w_gu_s = dummyTensor(2, &.{ @intCast(E), @intCast(2 * NI), @intCast(H / 64) }, .bfloat16);
    const w_gu_b = dummyTensor(3, &.{ @intCast(E), @intCast(2 * NI), @intCast(H / 64) }, .bfloat16);
    const sg_q = dummyTensor(4, &.{ @intCast(NS), @intCast(H / 4) }, .uint32);
    const sg_s = dummyTensor(5, &.{ @intCast(NS), @intCast(H / 128) }, .bfloat16);
    const sg_b = dummyTensor(6, &.{ @intCast(NS), @intCast(H / 128) }, .bfloat16);
    const su_q = dummyTensor(7, &.{ @intCast(NS), @intCast(H / 4) }, .uint32);
    const su_s = dummyTensor(8, &.{ @intCast(NS), @intCast(H / 128) }, .bfloat16);
    const su_b = dummyTensor(9, &.{ @intCast(NS), @intCast(H / 128) }, .bfloat16);
    const g_q = dummyTensor(10, &.{ 1, @intCast(H / 4) }, .uint32);
    const g_s = dummyTensor(11, &.{ 1, @intCast(H / 64) }, .bfloat16);
    const g_b = dummyTensor(12, &.{ 1, @intCast(H / 64) }, .bfloat16);
    const g_bf16 = dummyTensor(13, &.{ 1, @intCast(H) }, .bfloat16);

    const w_dn_q = dummyTensor(14, &.{ @intCast(E), @intCast(H), @intCast(NI / 8) }, .uint32);
    const w_dn_s = dummyTensor(15, &.{ @intCast(E), @intCast(H), @intCast(NI / 64) }, .bfloat16);
    const w_dn_b = dummyTensor(16, &.{ @intCast(E), @intCast(H), @intCast(NI / 64) }, .bfloat16);
    const sd_q = dummyTensor(17, &.{ @intCast(H), @intCast(NS / 4) }, .uint32);
    const sd_s = dummyTensor(18, &.{ @intCast(H), @intCast(NS / 128) }, .bfloat16);
    const sd_b = dummyTensor(19, &.{ @intCast(H), @intCast(NS / 128) }, .bfloat16);

    // Valid M=1..16 folded Q8-G64 gate + BF16 gate + single-owner M4 border pinning
    for ([_]u32{ 1, 2, 3, 4, 5, 6, 8, 16 }) |m| {
        const x = dummyTensor(20, &.{ @intCast(m), @intCast(H) }, .bfloat16);
        const rhs = dummyTensor(21, &.{@intCast(m * TOPK)}, .uint32);
        const scores = dummyTensor(22, &.{@intCast(m * TOPK)}, .bfloat16);
        const h_buf = dummyTensor(23, &.{ @intCast(m), @intCast(scratchStride(TOPK, NI, NS, true)) }, .bfloat16);
        const y_buf = dummyTensor(24, &.{ @intCast(m), @intCast(H) }, .bfloat16);

        const want_m4 = m >= MULTI_ROW_SHARED_MIN_M;
        try std.testing.expectEqual(want_m4, useMultiRowSharedM4(m));
        const routed_blocks: u32 = (TOPK * NI) / GU_ROWS;
        const shared_blocks: u32 = 1 + NS / GU_ROWS;
        const want_grid_y: u32 = if (want_m4)
            shared_blocks * ((m + 3) / 4) + routed_blocks * m
        else
            (routed_blocks + shared_blocks) * m;

        const gu_v = try validateGateUpSpec(.{
            .x_in = x,
            .rhs = rhs,
            .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
            .shared = .{ .folded_q8g128_gate_q8g64 = .{
                .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
                .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
                .shared_expert_gate = .{ .w_q = g_q, .scales = g_s, .biases = g_b },
            } },
            .y_out = h_buf,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        });
        try std.testing.expectEqual(@as(u32, 1 + 128 + 1024), gu_v.dims.total_blocks);
        try std.testing.expectEqual(if (want_m4) GateUpVariant.folded_q8g128_gate_q8g64_m4 else GateUpVariant.folded_q8g128_gate_q8g64, gu_v.dims.variant);
        try std.testing.expectEqual(want_grid_y, gu_v.dims.grid_y);

        const gu_bf16_v = try validateGateUpSpec(.{
            .x_in = x,
            .rhs = rhs,
            .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
            .shared = .{ .folded_q8g128_gate_bf16 = .{
                .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
                .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
                .shared_expert_gate_bf16 = g_bf16,
            } },
            .y_out = h_buf,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        });
        try std.testing.expectEqual(if (want_m4) GateUpVariant.folded_q8g128_gate_bf16_m4 else GateUpVariant.folded_q8g128_gate_bf16, gu_bf16_v.dims.variant);
        try std.testing.expectEqual(want_grid_y, gu_bf16_v.dims.grid_y);

        const h_ext = dummyTensor(27, &.{ @intCast(m), @intCast(scratchStride(TOPK, NI, 0, false)) }, .bfloat16);
        const gu_routed_v = try validateGateUpSpec(.{
            .x_in = x,
            .rhs = rhs,
            .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
            .shared = .external,
            .y_out = h_ext,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = 0,
            .topk = TOPK,
        });
        try std.testing.expectEqual(GateUpVariant.routed_only, gu_routed_v.dims.variant);
        try std.testing.expectEqual(routed_blocks * m, gu_routed_v.dims.grid_y);

        const dn_v = try validateDownSpec(.{
            .x_in = h_buf,
            .rhs = rhs,
            .scores = scores,
            .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
            .shared = .{ .folded_q8g128 = .{ .w_q = sd_q, .scales = sd_s, .biases = sd_b } },
            .y_out = y_buf,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        });
        try std.testing.expectEqual(if (m == 1) DownVariant.fast_folded_rps2 else DownVariant.fast_folded_rps4, dn_v.dims.variant);
        try std.testing.expectEqual(@as(u32, 9), dn_v.dims.npart);
    }

    // Fail-closed refusals: M=17, wrong topk, aliased output, bad dtype, bad K alignment
    const x17 = dummyTensor(30, &.{ 17, @intCast(H) }, .bfloat16);
    const rhs17 = dummyTensor(31, &.{17 * TOPK}, .uint32);
    const h17 = dummyTensor(32, &.{ 17, @intCast(scratchStride(TOPK, NI, NS, true)) }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, validateGateUpSpec(.{
        .x_in = x17,
        .rhs = rhs17,
        .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
        .shared = .{ .folded_q8g128_gate_q8g64 = .{
            .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
            .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
            .shared_expert_gate = .{ .w_q = g_q, .scales = g_s, .biases = g_b },
        } },
        .y_out = h17,
        .num_experts = E,
        .ni_dim = NI,
        .ns_dim = NS,
        .topk = TOPK,
    }));

    const x1 = dummyTensor(20, &.{ 1, @intCast(H) }, .bfloat16);
    const rhs1 = dummyTensor(21, &.{TOPK}, .uint32);
    const h1_alias = dummyTensor(20, &.{ 1, @intCast(scratchStride(TOPK, NI, NS, true)) }, .bfloat16);
    try std.testing.expectError(error.AliasedOutput, validateGateUpSpec(.{
        .x_in = x1,
        .rhs = rhs1,
        .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
        .shared = .{ .folded_q8g128_gate_q8g64 = .{
            .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
            .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
            .shared_expert_gate = .{ .w_q = g_q, .scales = g_s, .biases = g_b },
        } },
        .y_out = h1_alias,
        .num_experts = E,
        .ni_dim = NI,
        .ns_dim = NS,
        .topk = TOPK,
    }));

    const h1 = dummyTensor(23, &.{ 1, @intCast(scratchStride(TOPK, NI, NS, true)) }, .bfloat16);
    try std.testing.expectError(error.InvalidShape, validateGateUpSpec(.{
        .x_in = x1,
        .rhs = rhs1,
        .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
        .shared = .{ .folded_q8g128_gate_q8g64 = .{
            .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
            .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
            .shared_expert_gate = .{ .w_q = g_q, .scales = g_s, .biases = g_b },
        } },
        .y_out = h1,
        .num_experts = E,
        .ni_dim = NI,
        .ns_dim = NS,
        .topk = 6,
    }));

    // Fail-closed vector-load byte-offset alignment refusals (one per checked argument):
    // GateUp: x_in (16B), routed w_q (8B), sg_w_q (8B), su_w_q (8B), g_w_q (8B), g_w (8B).
    {
        const x_bad = dummyTensorOff(20, 8, &.{ 1, @intCast(H) }, .bfloat16);
        const wgu_bad = dummyTensorOff(1, 4, &.{ @intCast(E), @intCast(2 * NI), @intCast(H / 8) }, .uint32);
        const sg_bad = dummyTensorOff(4, 4, &.{ @intCast(NS), @intCast(H / 4) }, .uint32);
        const su_bad = dummyTensorOff(7, 4, &.{ @intCast(NS), @intCast(H / 4) }, .uint32);
        const gq_bad = dummyTensorOff(10, 4, &.{ 1, @intCast(H / 4) }, .uint32);
        const gw_bad = dummyTensorOff(13, 4, &.{ 1, @intCast(H) }, .bfloat16);

        const base_q8: GateUpSpec = .{
            .x_in = x1,
            .rhs = rhs1,
            .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
            .shared = .{ .folded_q8g128_gate_q8g64 = .{
                .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
                .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
                .shared_expert_gate = .{ .w_q = g_q, .scales = g_s, .biases = g_b },
            } },
            .y_out = h1,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        };
        var s = base_q8;
        s.x_in = x_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateGateUpSpec(s));

        s = base_q8;
        s.routed_gu.w_q = wgu_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateGateUpSpec(s));

        s = base_q8;
        s.shared.folded_q8g128_gate_q8g64.shared_gate.w_q = sg_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateGateUpSpec(s));

        s = base_q8;
        s.shared.folded_q8g128_gate_q8g64.shared_up.w_q = su_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateGateUpSpec(s));

        s = base_q8;
        s.shared.folded_q8g128_gate_q8g64.shared_expert_gate.w_q = gq_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateGateUpSpec(s));

        try std.testing.expectError(error.UnalignedBuffer, validateGateUpSpec(.{
            .x_in = x1,
            .rhs = rhs1,
            .routed_gu = .{ .w_q = w_gu_q, .scales = w_gu_s, .biases = w_gu_b },
            .shared = .{ .folded_q8g128_gate_bf16 = .{
                .shared_gate = .{ .w_q = sg_q, .scales = sg_s, .biases = sg_b },
                .shared_up = .{ .w_q = su_q, .scales = su_s, .biases = su_b },
                .shared_expert_gate_bf16 = gw_bad,
            } },
            .y_out = h1,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        }));
    }

    // DownCombine: x_in (16B at M=1 folded and M=4 external; 2B accepted at M=4 folded),
    // routed_dn.w_q (8B fast; 4B accepted for gen ni=384), sd_w_q (8B).
    {
        const sc1 = dummyTensor(22, &.{TOPK}, .bfloat16);
        const y1 = dummyTensor(24, &.{ 1, @intCast(H) }, .bfloat16);
        const h1_bad = dummyTensorOff(23, 8, &.{ 1, @intCast(scratchStride(TOPK, NI, NS, true)) }, .bfloat16);
        const wdn_bad = dummyTensorOff(14, 4, &.{ @intCast(E), @intCast(H), @intCast(NI / 8) }, .uint32);
        const sd_bad = dummyTensorOff(17, 4, &.{ @intCast(H), @intCast(NS / 4) }, .uint32);

        const base_dn1: DownCombineSpec = .{
            .x_in = h1,
            .rhs = rhs1,
            .scores = sc1,
            .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
            .shared = .{ .folded_q8g128 = .{ .w_q = sd_q, .scales = sd_s, .biases = sd_b } },
            .y_out = y1,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        };
        var d = base_dn1;
        d.x_in = h1_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateDownSpec(d));

        d = base_dn1;
        d.routed_dn.w_q = wdn_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateDownSpec(d));

        d = base_dn1;
        d.shared.folded_q8g128.w_q = sd_bad;
        try std.testing.expectError(error.UnalignedBuffer, validateDownSpec(d));

        // External shared M=4: X_AL16=true -> 8B offset on x_in MUST fail with UnalignedBuffer.
        const rhs4 = dummyTensor(21, &.{4 * TOPK}, .uint32);
        const sc4 = dummyTensor(22, &.{4 * TOPK}, .bfloat16);
        const y4 = dummyTensor(24, &.{ 4, @intCast(H) }, .bfloat16);
        const h4_ext_bad = dummyTensorOff(23, 8, &.{ 4, @intCast(scratchStride(TOPK, NI, 0, false)) }, .bfloat16);
        const sh4 = dummyTensor(25, &.{ 4, @intCast(H) }, .bfloat16);
        const sg4 = dummyTensor(26, &.{4}, .bfloat16);
        try std.testing.expectError(error.UnalignedBuffer, validateDownSpec(.{
            .x_in = h4_ext_bad,
            .rhs = rhs4,
            .scores = sc4,
            .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
            .shared = .{ .external = .{ .sh_in = sh4, .sg_logit = sg4 } },
            .y_out = y4,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = 0,
            .topk = TOPK,
        }));

        // Folded M=4: X_AL16=false (`packed_ushort4`) -> 2B offset on x_in IS accepted.
        const h4_fold_2b = dummyTensorOff(23, 2, &.{ 4, @intCast(scratchStride(TOPK, NI, NS, true)) }, .bfloat16);
        _ = try validateDownSpec(.{
            .x_in = h4_fold_2b,
            .rhs = rhs4,
            .scores = sc4,
            .routed_dn = .{ .w_q = w_dn_q, .scales = w_dn_s, .biases = w_dn_b },
            .shared = .{ .folded_q8g128 = .{ .w_q = sd_q, .scales = sd_s, .biases = sd_b } },
            .y_out = y4,
            .num_experts = E,
            .ni_dim = NI,
            .ns_dim = NS,
            .topk = TOPK,
        });

        // Gen path (`ni_dim = 384`, `routed_fast = false`, `uint` 4B load): 4B offset on w_q accepted,
        // 2B refused fail-closed by `op_contract.validate` element-size alignment (`uint32` -> 4B, #2017).
        const NI_GEN: u32 = 384;
        const h1_gen = dummyTensor(23, &.{ 1, @intCast(scratchStride(TOPK, NI_GEN, NS, true)) }, .bfloat16);
        const wdn_gen_4b = dummyTensorOff(14, 4, &.{ @intCast(E), @intCast(H), @intCast(NI_GEN / 8) }, .uint32);
        const wdn_gen_2b = dummyTensorOff(14, 2, &.{ @intCast(E), @intCast(H), @intCast(NI_GEN / 8) }, .uint32);
        const wdn_gen_s = dummyTensor(15, &.{ @intCast(E), @intCast(H), @intCast(NI_GEN / 64) }, .bfloat16);
        const wdn_gen_b = dummyTensor(16, &.{ @intCast(E), @intCast(H), @intCast(NI_GEN / 64) }, .bfloat16);
        _ = try validateDownSpec(.{
            .x_in = h1_gen,
            .rhs = rhs1,
            .scores = sc1,
            .routed_dn = .{ .w_q = wdn_gen_4b, .scales = wdn_gen_s, .biases = wdn_gen_b },
            .shared = .{ .folded_q8g128 = .{ .w_q = sd_q, .scales = sd_s, .biases = sd_b } },
            .y_out = y1,
            .num_experts = E,
            .ni_dim = NI_GEN,
            .ns_dim = NS,
            .topk = TOPK,
        });
        try std.testing.expectError(error.InvalidShape, validateDownSpec(.{
            .x_in = h1_gen,
            .rhs = rhs1,
            .scores = sc1,
            .routed_dn = .{ .w_q = wdn_gen_2b, .scales = wdn_gen_s, .biases = wdn_gen_b },
            .shared = .{ .folded_q8g128 = .{ .w_q = sd_q, .scales = sd_s, .biases = sd_b } },
            .y_out = y1,
            .num_experts = E,
            .ni_dim = NI_GEN,
            .ns_dim = NS,
            .topk = TOPK,
        }));
    }
}

test "host: moe_decode_dispatch MULTI_ROW_SHARED_MIN_M border and served bundle registration" {
    try std.testing.expectEqual(@as(u32, 4), MULTI_ROW_SHARED_MIN_M);
    try std.testing.expect(!useMultiRowSharedM4(1));
    try std.testing.expect(!useMultiRowSharedM4(2));
    try std.testing.expect(!useMultiRowSharedM4(3));
    try std.testing.expect(useMultiRowSharedM4(4));
    try std.testing.expect(useMultiRowSharedM4(5));
    try std.testing.expect(useMultiRowSharedM4(8));
    try std.testing.expect(useMultiRowSharedM4(16));

    // Verify both < MULTI_ROW_SHARED_MIN_M and >= MULTI_ROW_SHARED_MIN_M Launch-1 PSOs are distinct
    // and registered in allServedBundles() so AOT capture compiles both with rt_jit == 0.
    try std.testing.expect(!std.mem.eql(u8, bundle_gu_q8g128_g_q8g64.fn_name_z, bundle_gu_q8g128_g_q8g64_m4.fn_name_z));
    try std.testing.expect(!std.mem.eql(u8, bundle_gu_q8g128_g_bf16.fn_name_z, bundle_gu_q8g128_g_bf16_m4.fn_name_z));

    const served = allServedBundles();
    try std.testing.expectEqual(graphs.GRAPHS.len, served.len);
    const required = [_][]const u8{
        bundle_gu_q8g128_g_q8g64.fn_name_z,
        bundle_gu_q8g128_g_q8g64_m4.fn_name_z,
        bundle_gu_q8g128_g_bf16.fn_name_z,
        bundle_gu_q8g128_g_bf16_m4.fn_name_z,
        bundle_gu_routed.fn_name_z,
    };
    for (required) |fn_name| {
        var found = false;
        for (served) |b| {
            if (std.mem.eql(u8, b.fn_name_z, fn_name)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
}
