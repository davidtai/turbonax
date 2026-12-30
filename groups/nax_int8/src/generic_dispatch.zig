// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 Fast 8-bit NAX graphs (`turbonax-nax-int8`).
//!
//! Covers 14 dispatched graphs:
//! - Dense & narrow INT8 NAX (`NaxInt8MatmulCore`, 3 graphs)
//! - Wave-31B 0-ULP ping-pong `x_smem` Decode GEMV (`NaxInt8GemvCore`, 5 graphs)
//! - Composable MoE Grouped-GEMM + deterministic `DET_I32`/`DET5` scatter (`NaxInt8MoeCore`, 6 graphs)
//!
//! All dispatches validate shapes, dtypes, row-contiguity, extent, and aliasing via
//! Quicksilver's `op_contract` (CBC memory ready; zero internal GPU allocations).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("turbonax_fusion_generated");
const all_graphs = @import("graphs.zig");
const graphs = @import("generic_graphs.zig");

const op_contract = qs.op_contract;

pub const NaxInt8GemmParams = graphs.NaxInt8GemmParams;
pub const NaxInt8MoeParams = graphs.NaxInt8MoeParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const WeightFormat = enum(u8) {
    i8_b256f,
    i8_br,
    hint4l_g16,
    hint4m_g32,
    hint8_packed,
    gguf_q8_0,
    mxfp4_int8,
};

pub const EpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
};

pub const MoeEpilogueKind = enum(u8) {
    grouped_bf16,
    weighted_scatter_f32,
    det_i32_scatter,
    det5_scatter,
};

pub const CoreKind = enum(u8) {
    dense_bm64,
    narrow_m16_bn64,
    narrow_m16_bn32,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: u32,
};

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const SelectError = error{
    UnsupportedComposition,
};

pub const DispatchError = qs.Error || SelectError || OccupancyError;

pub const Int8ActSpec = struct {
    x_q: qs.Tensor,
    x_scales: qs.Tensor,
};

pub const Int8B256Weight = struct {
    w_q: qs.Tensor,
    w_s: qs.Tensor,
};

pub const Hint4Weight = struct {
    w_packed: qs.Tensor,
    mscales: qs.Tensor,
    w_s: qs.Tensor,
};

pub const PackedBlockWeight = struct {
    w_packed: qs.Tensor,
};

pub const WeightSpec = union(WeightFormat) {
    i8_b256f: Int8B256Weight,
    i8_br: Int8B256Weight,
    hint4l_g16: Hint4Weight,
    hint4m_g32: Hint4Weight,
    hint8_packed: PackedBlockWeight,
    gguf_q8_0: PackedBlockWeight,
    mxfp4_int8: PackedBlockWeight,

    pub fn format(self: WeightSpec) WeightFormat {
        return std.meta.activeTag(self);
    }
};

pub const EpilogueSpec = union(EpilogueKind) {
    none: void,
    residual_add: qs.Tensor,
    bias_add: qs.Tensor,

    pub fn kind(self: EpilogueSpec) EpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const MoeRoutingSpec = struct {
    expert_offsets: qs.Tensor,
    token_indices: qs.Tensor,
};

pub const MoeScatterSpec = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
};

pub const MoeDetI32ScatterSpec = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
    y_hi: qs.Tensor,
    y_ovf: qs.Tensor,
    y_row_ovf: qs.Tensor,
};

pub const MoeDet5ScatterSpec = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
    ovf_idx: qs.Tensor, // [262144] u32
    ovf_val: qs.Tensor, // [262144] i32
    ovf_cnt: qs.Tensor, // [1] u32
};

pub const MoeEpilogueSpec = union(MoeEpilogueKind) {
    grouped_bf16: void,
    weighted_scatter_f32: MoeScatterSpec,
    det_i32_scatter: MoeDetI32ScatterSpec,
    det5_scatter: MoeDet5ScatterSpec,

    pub fn kind(self: MoeEpilogueSpec) MoeEpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    metrics: PsoMetrics,
};

pub fn staticSmemBytes(comptime id: []const u8) u32 {
    if (std.mem.eql(u8, id, "nax_int8_gemm_i8_b256f_bf16")) return 4096;
    if (std.mem.eql(u8, id, "nax_int8_gemm_hint4l_g16_bf16")) return 14336;
    if (std.mem.eql(u8, id, "nax_int8_narrow_m16_bn64_bf16")) return 12288;
    if (std.mem.eql(u8, id, "nax_int8_gemv_hint4l_g16_m1_bf16")) return 1024;
    if (std.mem.startsWith(u8, id, "nax_int8_gemv_i8_b256f_m")) return 0;
    if (std.mem.startsWith(u8, id, "nax_int8_moe_")) return 10752;
    @compileError("missing staticSmemBytes entry for generic_dispatch graph: " ++ id);
}

pub fn psoMetrics(pso: qs.Pipeline, fallback_static_tg_bytes: u32) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.max_tg_threads,
        .thread_execution_width = pso.simd_width,
        .static_tg_memory_bytes = pso.staticThreadgroupMemoryLength() orelse fallback_static_tg_bytes,
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (metrics.thread_execution_width != SIMD_WIDTH) return error.OccupancyFloorFailed;
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) return error.OccupancyFloorFailed;
    if (metrics.static_tg_memory_bytes > contract.max_static_tg_sram_bytes) return error.ThreadgroupSramExceeded;
}

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime optBufSlot(root, name) orelse @compileError("missing buffer slot: " ++ name);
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

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

const OwnedGraphBundle = struct {
    entry: all_graphs.GraphEntry,
    bundle: qs.KernelBundle,
};

/// Single-owner lookup: returns both the `GraphEntry` from `graphs.GRAPHS` (the exact table
/// `turbonax-fusion-gen` emits from) and its matching `fusion_gen` bundle from one `id`.
fn ownedEntry(comptime id: []const u8) OwnedGraphBundle {
    return comptime blk: {
        @setEvalBranchQuota(200_000);
        var matches: usize = 0;
        var found: ?all_graphs.GraphEntry = null;
        for (all_graphs.GRAPHS) |entry| {
            if (std.mem.eql(u8, entry.graph.single.id(), id)) {
                matches += 1;
                found = entry;
            }
        }
        if (matches == 0) @compileError("graph id not owned by graphs.GRAPHS (codegen table): " ++ id);
        if (matches > 1) @compileError("duplicate graph id in graphs.GRAPHS: " ++ id);
        const entry = found.?;
        const bundle: qs.KernelBundle = .{
            .fn_name_z = @field(fusion_gen, id ++ "_metal_fn"),
            .msl_source = @field(fusion_gen, id ++ "_metal_msl"),
            .math_mode = @field(fusion_gen, id ++ "_metal_math_mode"),
        };
        assertGraphOwnsBundle(entry.graph, bundle);
        break :blk .{ .entry = entry, .bundle = bundle };
    };
}

/// Comptime guard proving that `g` is the exact graph in `graphs.GRAPHS` that generated `bundle`
/// (matching unique id, root tag, core C++ symbol/header, buffer slots, and params ABI).
fn assertGraphOwnsBundle(comptime g: fusion.tree.Graph, comptime bundle: qs.KernelBundle) void {
    comptime {
        @setEvalBranchQuota(200_000);
        const root = g.single;
        const id = root.id();
        const expected_fn = "qs_fus__" ++ id;
        if (!std.mem.eql(u8, bundle.fn_name_z, expected_fn)) {
            @compileError("fusion_gen bundle fn '" ++ bundle.fn_name_z ++ "' does not match bound graph id '" ++ id ++ "'");
        }
        var matches: usize = 0;
        var owned_graph: ?fusion.tree.Graph = null;
        for (all_graphs.GRAPHS) |entry| {
            if (std.mem.eql(u8, entry.graph.single.id(), id)) {
                matches += 1;
                owned_graph = entry.graph;
            }
        }
        if (matches != 1) {
            @compileError("bound graph '" ++ id ++ "' must appear exactly once in graphs.GRAPHS");
        }
        const owned = owned_graph.?.single;
        if (std.meta.activeTag(owned) != std.meta.activeTag(root)) {
            @compileError("bound graph root kind differs from graphs.GRAPHS owner for '" ++ id ++ "'");
        }
        if (!std.mem.eql(u8, root.contract().cpp_symbol, owned.contract().cpp_symbol) or
            !std.mem.eql(u8, root.contract().cpp_header, owned.contract().cpp_header))
        {
            @compileError("bound graph core symbol/header differs from graphs.GRAPHS owner for '" ++ id ++ "'");
        }
        const bound_abi = fusion.params.deriveRootAbiLayout(root, .metal);
        const owned_abi = fusion.params.deriveRootAbiLayout(owned, .metal);
        if (bound_abi.buffers.len != owned_abi.buffers.len or
            bound_abi.params_size != owned_abi.params_size or
            bound_abi.params_buffer_index != owned_abi.params_buffer_index)
        {
            @compileError("bound graph ABI layout differs from graphs.GRAPHS owner for '" ++ id ++ "'");
        }
        for (bound_abi.buffers, owned_abi.buffers) |bb, ob| {
            if (bb.index != ob.index or !std.mem.eql(u8, bb.name, ob.name)) {
                @compileError("bound graph buffer slot differs from graphs.GRAPHS owner for '" ++ id ++ "'");
            }
        }
    }
}

fn compileAndValidate(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    nsg: u32,
    expected_static_tg_bytes: u32,
) (qs.Error || OccupancyError)!struct { pso: qs.Pipeline, metrics: PsoMetrics } {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return error.UnsupportedOperation;
    const pso = try cache.getOrCompileBundle(dev, bundle);
    const metrics = psoMetrics(pso, expected_static_tg_bytes);
    try validatePsoOccupancy(metrics, .{
        .required_tg_threads = nsg * SIMD_WIDTH,
        .required_simdgroups = nsg,
        .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
    });
    return .{ .pso = pso, .metrics = metrics };
}

// ── Shared op_contract Validation ────────────────────────────────────────────

pub const Arg = enum(u8) {
    x_in = 0,
    x_s = 1,
    w0 = 2,
    w1 = 3,
    w2 = 4,
    epi = 5,
    y_out = 6,
};

pub const Route = enum(u8) { metal = 0 };

pub const DenseScalars = struct {
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    is_gemv: bool,
    /// Required divisibility of output width `N` (`64` for `narrow_m16_bn64` where
    /// `NaxMatmulDispatch<false, true>` skips partial tiles `n0 + BN > N`; `1` otherwise).
    n_multiple: u32,
};

pub const DenseRefusal = struct {
    buf: [128]u8,
    len: usize,

    pub fn message(self: *const DenseRefusal) []const u8 {
        return self.buf[0..self.len];
    }
};

threadlocal var last_dense_refusal: ?DenseRefusal = null;

pub fn takeLastDenseRefusal() ?DenseRefusal {
    defer last_dense_refusal = null;
    return last_dense_refusal;
}

fn recordDenseRefusal(comptime fmt: []const u8, args: anytype) void {
    var r: DenseRefusal = .{ .buf = @splat(0), .len = 0 };
    const s = std.fmt.bufPrint(&r.buf, fmt, args) catch r.buf[0..0];
    r.len = s.len;
    last_dense_refusal = r;
    if (!builtin.is_test) {
        std.log.err("{s}", .{s});
    }
}

pub const DenseDims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn validateDenseDims(facts: *const op_contract.Facts(Arg), sc: DenseScalars) op_contract.Error!op_contract.Need(Arg, DenseDims) {
    if (sc.n_multiple == 0) return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const ym = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (ym != m) return error.InvalidShape;
    if (sc.n_multiple > 1 and (n % sc.n_multiple) != 0) {
        recordDenseRefusal(
            "turbonax-nax-int8: dense narrow matmul requires N to be a multiple of {d}, got N={d}",
            .{ sc.n_multiple, n },
        );
        return error.InvalidShape;
    }

    if (sc.is_gemv) {
        if (xf.dtype != .bfloat16) return error.InvalidDType;
        if (!op_contract.isByteOffsetAligned(xf, 16)) return error.InvalidShape;
    } else {
        if (xf.dtype != .int8) return error.InvalidDType;
    }

    const fg: u32 = switch (sc.weight_format) {
        .gguf_q8_0, .mxfp4_int8 => 32,
        else => 256,
    };
    if ((k % fg) != 0) return error.InvalidShape;
    const nb: u64 = k / fg;
    const m64: u64 = m;
    const n64: u64 = n;
    const k64: u64 = k;

    var xs_elems: u64 = 0;
    if (!sc.is_gemv) {
        const xsf = facts.get(.x_s) orelse return error.InvalidShape;
        if (xsf.dtype != .float32) return error.InvalidDType;
        xs_elems = try op_contract.checkedMulU64(m64, nb);
    }

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;
    switch (sc.weight_format) {
        .i8_b256f => {
            if (w0f.dtype != .int8) return error.InvalidDType;
            if (sc.is_gemv and !op_contract.isByteOffsetAligned(w0f, 16)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(nb, n64);
        },
        .i8_br => {
            if (w0f.dtype != .int8) return error.InvalidDType;
            if (sc.is_gemv and !op_contract.isByteOffsetAligned(w0f, 16)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            w1_elems = n64;
        },
        .hint4l_g16, .hint4m_g32 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(w0f, 8)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(n64, k64 / 2);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const want_ms_dt: qs.DType = if (sc.weight_format == .hint4l_g16) .uint64 else .uint32;
            if (w1f.dtype != want_ms_dt) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(n64, nb);
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w2f.dtype != .float32) return error.InvalidDType;
            w2_elems = try op_contract.checkedMulU64(nb, n64);
        },
        .hint8_packed => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(w0f, 4)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(n64, nb), 260);
        },
        .gguf_q8_0 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(n64, nb), 34);
        },
        .mxfp4_int8 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(n64, nb), 17);
        },
    }

    var epi_elems: u64 = 0;
    switch (sc.epilogue) {
        .none => {},
        .residual_add => {
            const ef = facts.get(.epi) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            epi_elems = try op_contract.checkedMulU64(m64, n64);
        },
        .bias_add => {
            const ef = facts.get(.epi) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            epi_elems = n64;
        },
    }

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_in = try op_contract.checkedMulU64(m64, k64),
            .x_s = xs_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .epi = epi_elems,
            .y_out = try op_contract.checkedMulU64(m64, n64),
        }),
    };
}

const SHARED_ARGS: std.enums.EnumArray(Arg, op_contract.ArgContract(Route)) = .init(.{
    .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .bfloat16 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .x_s = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w1 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint32, .uint64 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w2 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .epi = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
});

fn denseContract(comptime sym: [:0]const u8) op_contract.OpContract(Arg, Route, DenseScalars, DenseDims) {
    return .{
        .args = SHARED_ARGS,
        .kernels = .init(.{ .metal = &.{sym} }),
        .dims = validateDenseDims,
    };
}

fn encodeMatmulCommon(
    comptime owned: OwnedGraphBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_in: qs.Tensor,
    x_s: ?qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
    is_gemv: bool,
) DispatchError!DispatchResult {
    comptime assertGraphOwnsBundle(owned.entry.graph, owned.bundle);
    const root = owned.entry.graph.single;
    const bundle = owned.bundle;
    const tc_bm: u32 = switch (root) {
        .matmul => |m| @as(u32, m.tile_config.bm),
        .gemv => owned.entry.gemv_tile.?.bm,
        else => unreachable,
    };
    const tc_bn: u32 = switch (root) {
        .matmul => |m| @as(u32, m.tile_config.bn),
        .gemv => owned.entry.gemv_tile.?.bn,
        else => unreachable,
    };
    const tc_nsg: u32 = switch (root) {
        .matmul => |m| @as(u32, m.tile_config.nsg),
        .gemv => owned.entry.gemv_tile.?.nsg,
        else => unreachable,
    };
    const tc_swz: u8 = switch (root) {
        .matmul => |m| m.tile_config.swz,
        .gemv => 0,
        else => unreachable,
    };
    const tc_paired_n: bool = switch (root) {
        .matmul => |m| m.tile_config.paired_n,
        .gemv => false,
        else => unreachable,
    };
    // `NaxMatmulDispatch<false, true>` (BM=16 narrow) returns early when `n0 + BN > N`,
    // and `NaxMatmulDispatch<true, false>` (paired N) drops `INTER % BN`; enforce full-tile `N`.
    const tc_n_multiple: u32 = if (!is_gemv and (tc_bm == 16 or tc_paired_n)) tc_bn else 1;

    var w0: qs.Tensor = undefined;
    var w1: ?qs.Tensor = null;
    var w2: ?qs.Tensor = null;
    switch (weight) {
        .i8_b256f, .i8_br => |w| {
            w0 = w.w_q;
            w1 = w.w_s;
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            w0 = w.w_packed;
            w1 = w.mscales;
            w2 = w.w_s;
        },
        .hint8_packed, .gguf_q8_0, .mxfp4_int8 => |w| {
            w0 = w.w_packed;
        },
    }
    const epi_t: ?qs.Tensor = switch (epilogue) {
        .none => null,
        .residual_add, .bias_add => |t| t,
    };

    const facts: op_contract.Facts(Arg) = .init(.{
        .x_in = x_in.facts(),
        .x_s = if (x_s) |t| t.facts() else null,
        .w0 = w0.facts(),
        .w1 = if (w1) |t| t.facts() else null,
        .w2 = if (w2) |t| t.facts() else null,
        .epi = if (epi_t) |t| t.facts() else null,
        .y_out = y_out.facts(),
    });
    const ct = comptime denseContract(bundle.fn_name_z);
    const v = try op_contract.validate(&ct, .metal, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
        .is_gemv = is_gemv,
        .n_multiple = tc_n_multiple,
    });

    const compiled = try compileAndValidate(dev, cache, bundle, tc_nsg, comptime staticSmemBytes(root.id()));
    const p: NaxInt8GemmParams = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const tm = ceilDiv(v.dims.m, tc_bm);
    const tn = ceilDiv(v.dims.n, tc_bn);
    const grid: [3]u32 = if (is_gemv)
        .{ tn, 1, 1 }
    else if (tc_swz > 0 or tc_bm == 16)
        .{ tm * tn, 1, 1 }
    else
        .{ tn, tm, 1 };
    const tg: [3]u32 = if (is_gemv)
        .{ SIMD_WIDTH, tc_nsg, 1 }
    else
        .{ tc_nsg * SIMD_WIDTH, 1, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(x_in, comptime bufSlot(root, "x_in"));
    if (comptime optBufSlot(root, "x_scale")) |slot| {
        if (x_s) |t| try enc.setTensorReadOnly(t, slot);
    } else if (comptime optBufSlot(root, "x_s")) |slot| {
        if (x_s) |t| try enc.setTensorReadOnly(t, slot);
    }
    switch (weight) {
        .i8_b256f, .i8_br => |w| {
            if (comptime optBufSlot(root, "w_q")) |slot| try enc.setTensorReadOnly(w.w_q, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
            if (comptime optBufSlot(root, "mscales")) |slot| try enc.setTensorReadOnly(w.mscales, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint8_packed, .gguf_q8_0, .mxfp4_int8 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
        },
    }
    switch (epilogue) {
        .none => {},
        .residual_add => |t| {
            if (comptime optBufSlot(root, "residual")) |slot| try enc.setTensorReadOnly(t, slot);
        },
        .bias_add => |t| {
            if (comptime optBufSlot(root, "bias")) |slot| try enc.setTensorReadOnly(t, slot);
        },
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxInt8GemmParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

/// Dispatch any supported dense or narrow INT8 NAX composable graph.
pub fn encodeDense(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    core: CoreKind,
    act: Int8ActSpec,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    if (epilogue.kind() != .none) return error.UnsupportedComposition;
    switch (core) {
        .dense_bm64 => switch (weight.format()) {
            .i8_b256f => return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemm_i8_b256f_bf16"), dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false),
            .hint4l_g16 => return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemm_hint4l_g16_bf16"), dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false),
            else => return error.UnsupportedComposition,
        },
        .narrow_m16_bn64 => if (weight.format() == .i8_b256f)
            return encodeMatmulCommon(comptime ownedEntry("nax_int8_narrow_m16_bn64_bf16"), dev, cache, enc, act.x_q, act.x_scales, weight, epilogue, y_out, false)
        else
            return error.UnsupportedComposition,
        .narrow_m16_bn32 => return error.UnsupportedComposition,
    }
}

/// Dispatch Decode GEMV (`M = 1..4` for `.i8_b256f`, `M = 1` for `.hint4l_g16`) over pre-rotated BF16 activations.
/// Each `.i8_b256f` row count binds slots and kernel from the matching served `BM = m_rows` graph in `graphs.GRAPHS`.
pub fn encodeGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot_bf16: qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    const m_rows = x_rot_bf16.shape[0];
    if (m_rows <= 0 or m_rows > 4) return error.InvalidShape;
    if (epilogue.kind() != .none) return error.UnsupportedComposition;
    switch (weight.format()) {
        .i8_b256f => switch (m_rows) {
            1 => return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemv_i8_b256f_m1_bf16"), dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true),
            2 => return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemv_i8_b256f_m2_bf16"), dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true),
            3 => return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemv_i8_b256f_m3_bf16"), dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true),
            4 => return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemv_i8_b256f_m4_bf16"), dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true),
            else => unreachable,
        },
        .hint4l_g16 => {
            if (m_rows != 1) return error.UnsupportedComposition;
            return encodeMatmulCommon(comptime ownedEntry("nax_int8_gemv_hint4l_g16_m1_bf16"), dev, cache, enc, x_rot_bf16, null, weight, epilogue, y_out, true);
        },
        else => return error.UnsupportedComposition,
    }
}

// ── Composable MoE Grouped-GEMM Dispatch ─────────────────────────────────────

pub const MoeArg = enum(u8) {
    expert_offsets = 0,
    token_indices = 1,
    x_in = 2,
    x_s = 3,
    w0 = 4,
    w1 = 5,
    w2 = 6,
    scatter_indices = 7,
    route_weights = 8,
    y_out = 9,
    y_hi = 10,
    y_ovf = 11,
    y_row_ovf = 12,
    ovf_idx = 13,
    ovf_val = 14,
    ovf_cnt = 15,
};

pub const MoeScalars = struct {
    weight_format: WeightFormat,
    epilogue: MoeEpilogueKind,
    max_m_tiles_per_expert: u32,
};

pub const MoeDims = struct {
    num_experts: u32,
    num_tokens: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
    max_m_tiles_per_expert: u32,
};

fn validateMoeDims(facts: *const op_contract.Facts(MoeArg), sc: MoeScalars) op_contract.Error!op_contract.Need(MoeArg, MoeDims) {
    if (sc.max_m_tiles_per_expert == 0) return error.InvalidShape;
    const off_f = facts.get(.expert_offsets) orelse return error.InvalidShape;
    const tok_f = facts.get(.token_indices) orelse return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const xsf = facts.get(.x_s) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (off_f.ndim != 1 or tok_f.ndim != 1 or xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;
    const off_len = try op_contract.checkedPosDimU32(off_f.shape[0]);
    if (off_len < 2) return error.InvalidShape;
    const num_experts = off_len - 1;
    const total_assignments = try op_contract.checkedPosDimU32(tok_f.shape[0]);
    const num_tokens = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    switch (sc.epilogue) {
        .grouped_bf16 => {
            if (yf.dtype != .bfloat16 or y_rows != total_assignments) return error.InvalidShape;
        },
        .weighted_scatter_f32 => {
            if (yf.dtype != .float32 or y_rows == 0 or y_rows > num_tokens) return error.InvalidShape;
        },
        .det_i32_scatter => {
            if (yf.dtype != .int32 or y_rows == 0 or y_rows > num_tokens) return error.InvalidShape;
            const yhf = facts.get(.y_hi) orelse return error.InvalidShape;
            const yof = facts.get(.y_ovf) orelse return error.InvalidShape;
            const yrf = facts.get(.y_row_ovf) orelse return error.InvalidShape;
            if (yhf.ndim != 2 or yhf.shape[0] != y_rows or yhf.shape[1] != n) return error.InvalidShape;
            if (yof.shape[0] < 1) return error.InvalidShape;
            if (yrf.shape[0] < ceilDiv(y_rows, 32)) return error.InvalidShape;
        },
        .det5_scatter => {
            if (yf.dtype != .int32 or y_rows == 0 or y_rows > num_tokens) return error.InvalidShape;
            const oif = facts.get(.ovf_idx) orelse return error.InvalidShape;
            const ovf = facts.get(.ovf_val) orelse return error.InvalidShape;
            const ocf = facts.get(.ovf_cnt) orelse return error.InvalidShape;
            if (oif.shape[0] < 262144 or ovf.shape[0] < 262144) return error.InvalidShape;
            if (ocf.shape[0] < 1) return error.InvalidShape;
        },
    }

    const fg: u32 = if (sc.weight_format == .mxfp4_int8) 32 else 256;
    if ((k % fg) != 0) return error.InvalidShape;
    const nb: u64 = k / fg;
    const e64: u64 = num_experts;
    const nt64: u64 = num_tokens;
    const ta64: u64 = total_assignments;
    const n64: u64 = n;
    const k64: u64 = k;
    const en64 = try op_contract.checkedMulU64(e64, n64);
    if (xsf.dtype != .float32) return error.InvalidDType;
    // `NaxInt8MoeCore::stage_gathered_a` loads `x_in` via `const device uint4*` (16B-aligned).
    if (!op_contract.isByteOffsetAligned(xf, 16)) return error.InvalidShape;

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;
    switch (sc.weight_format) {
        .i8_b256f => {
            if (w0f.dtype != .int8) return error.InvalidDType;
            // `NaxInt8MoeCore::stage_expert_w` loads direct `w_q` via `const device uint4*` (16B-aligned).
            if (!op_contract.isByteOffsetAligned(w0f, 16)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(en64, k64);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(en64, nb);
        },
        .hint4l_g16, .hint4m_g32 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            // `Hint4lG16/Hint4mG32TgpWeightLoader::stage_tgp` loads `w_packed` via `const device uint2*` (8B-aligned).
            if (!op_contract.isByteOffsetAligned(w0f, 8)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(en64, k64 / 2);
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const want_ms_dt: qs.DType = if (sc.weight_format == .hint4l_g16) .uint64 else .uint32;
            if (w1f.dtype != want_ms_dt) return error.InvalidDType;
            w1_elems = try op_contract.checkedMulU64(en64, nb);
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w2f.dtype != .float32) return error.InvalidDType;
            w2_elems = try op_contract.checkedMulU64(en64, nb);
        },
        .hint8_packed => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            if (!op_contract.isByteOffsetAligned(w0f, 4)) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(en64, nb), 260);
        },
        .mxfp4_int8 => {
            if (w0f.dtype != .uint8) return error.InvalidDType;
            w0_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(en64, nb), 17);
        },
        else => return error.InvalidShape,
    }

    const scat_elems: u64 = if (sc.epilogue != .grouped_bf16) ta64 else 0;
    const y_elems = try op_contract.checkedMulU64(y_rows, n64);
    const y_hi_elems: u64 = if (sc.epilogue == .det_i32_scatter) y_elems else 0;
    const y_ovf_elems: u64 = if (sc.epilogue == .det_i32_scatter) 1 else 0;
    const y_row_ovf_elems: u64 = if (sc.epilogue == .det_i32_scatter) ceilDiv(y_rows, 32) else 0;
    const ovf_log_elems: u64 = if (sc.epilogue == .det5_scatter) 262144 else 0;
    const ovf_cnt_elems: u64 = if (sc.epilogue == .det5_scatter) 1 else 0;
    return .{
        .dims = .{ .num_experts = num_experts, .num_tokens = num_tokens, .total_assignments = total_assignments, .n = n, .k = k, .max_m_tiles_per_expert = sc.max_m_tiles_per_expert },
        .elems = .init(.{
            .expert_offsets = off_len,
            .token_indices = ta64,
            .x_in = try op_contract.checkedMulU64(nt64, k64),
            .x_s = try op_contract.checkedMulU64(nt64, nb),
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .scatter_indices = scat_elems,
            .route_weights = scat_elems,
            .y_out = y_elems,
            .y_hi = y_hi_elems,
            .y_ovf = y_ovf_elems,
            .y_row_ovf = y_row_ovf_elems,
            .ovf_idx = ovf_log_elems,
            .ovf_val = ovf_log_elems,
            .ovf_cnt = ovf_cnt_elems,
        }),
    };
}

const MOE_ARGS: std.enums.EnumArray(MoeArg, op_contract.ArgContract(Route)) = .init(.{
    .expert_offsets = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .token_indices = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .x_s = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w0 = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.range(1, 2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w1 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint32, .uint64 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .w2 = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.range(1, 3), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .scatter_indices = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .route_weights = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_out = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .int32 }), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_hi = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    .y_ovf = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .y_row_ovf = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .ovf_idx = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .ovf_val = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
    .ovf_cnt = .{ .role = .buffer_rw, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
});

fn moeContract(comptime sym: [:0]const u8) op_contract.OpContract(MoeArg, Route, MoeScalars, MoeDims) {
    return .{
        .args = MOE_ARGS,
        .kernels = .init(.{ .metal = &.{sym} }),
        .dims = validateMoeDims,
    };
}

fn encodeMoeCommon(
    comptime owned: OwnedGraphBundle,
    comptime epilogue_kind: MoeEpilogueKind,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    act: Int8ActSpec,
    weight: WeightSpec,
    epilogue: MoeEpilogueSpec,
    y_out: qs.Tensor,
    max_m_tiles_per_expert: u32,
) DispatchError!DispatchResult {
    comptime assertGraphOwnsBundle(owned.entry.graph, owned.bundle);
    const root = owned.entry.graph.single;
    const bundle = owned.bundle;
    const tc_bn: u32 = @as(u32, root.matmul.tile_config.bn);
    const tc_nsg: u32 = @as(u32, root.matmul.tile_config.nsg);

    var w0: qs.Tensor = undefined;
    var w1: ?qs.Tensor = null;
    var w2: ?qs.Tensor = null;
    switch (weight) {
        .i8_b256f => |w| {
            w0 = w.w_q;
            w1 = w.w_s;
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            w0 = w.w_packed;
            w1 = w.mscales;
            w2 = w.w_s;
        },
        .hint8_packed, .mxfp4_int8 => |w| {
            w0 = w.w_packed;
        },
        else => return error.UnsupportedComposition,
    }
    const scat_idx: ?qs.Tensor = switch (epilogue) {
        .grouped_bf16 => null,
        .weighted_scatter_f32 => |s| s.scatter_indices,
        .det_i32_scatter => |s| s.scatter_indices,
        .det5_scatter => |s| s.scatter_indices,
    };
    const route_w: ?qs.Tensor = switch (epilogue) {
        .grouped_bf16 => null,
        .weighted_scatter_f32 => |s| s.route_weights,
        .det_i32_scatter => |s| s.route_weights,
        .det5_scatter => |s| s.route_weights,
    };
    const y_hi_t: ?qs.Tensor = switch (epilogue) {
        .det_i32_scatter => |s| s.y_hi,
        else => null,
    };
    const y_ovf_t: ?qs.Tensor = switch (epilogue) {
        .det_i32_scatter => |s| s.y_ovf,
        else => null,
    };
    const y_row_ovf_t: ?qs.Tensor = switch (epilogue) {
        .det_i32_scatter => |s| s.y_row_ovf,
        else => null,
    };
    const ovf_idx_t: ?qs.Tensor = switch (epilogue) {
        .det5_scatter => |s| s.ovf_idx,
        else => null,
    };
    const ovf_val_t: ?qs.Tensor = switch (epilogue) {
        .det5_scatter => |s| s.ovf_val,
        else => null,
    };
    const ovf_cnt_t: ?qs.Tensor = switch (epilogue) {
        .det5_scatter => |s| s.ovf_cnt,
        else => null,
    };

    const facts: op_contract.Facts(MoeArg) = .init(.{
        .expert_offsets = routing.expert_offsets.facts(),
        .token_indices = routing.token_indices.facts(),
        .x_in = act.x_q.facts(),
        .x_s = act.x_scales.facts(),
        .w0 = w0.facts(),
        .w1 = if (w1) |t| t.facts() else null,
        .w2 = if (w2) |t| t.facts() else null,
        .scatter_indices = if (scat_idx) |t| t.facts() else null,
        .route_weights = if (route_w) |t| t.facts() else null,
        .y_out = y_out.facts(),
        .y_hi = if (y_hi_t) |t| t.facts() else null,
        .y_ovf = if (y_ovf_t) |t| t.facts() else null,
        .y_row_ovf = if (y_row_ovf_t) |t| t.facts() else null,
        .ovf_idx = if (ovf_idx_t) |t| t.facts() else null,
        .ovf_val = if (ovf_val_t) |t| t.facts() else null,
        .ovf_cnt = if (ovf_cnt_t) |t| t.facts() else null,
    });
    const ct = comptime moeContract(bundle.fn_name_z);
    const v = try op_contract.validate(&ct, .metal, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
        .max_m_tiles_per_expert = max_m_tiles_per_expert,
    });

    const compiled = try compileAndValidate(dev, cache, bundle, tc_nsg, comptime staticSmemBytes(root.id()));
    const p: NaxInt8MoeParams = .{
        .num_experts = v.dims.num_experts,
        .num_tokens = v.dims.num_tokens,
        .total_assignments = v.dims.total_assignments,
        .n_dim = v.dims.n,
        .k_dim = v.dims.k,
    };
    const grid: [3]u32 = .{ ceilDiv(v.dims.n, tc_bn), v.dims.max_m_tiles_per_expert, v.dims.num_experts };
    const tg: [3]u32 = .{ SIMD_WIDTH, tc_nsg, 1 };

    try enc.bindPipeline(v.ticket(), compiled.pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(act.x_q, comptime bufSlot(root, "x_in"));
    if (comptime optBufSlot(root, "x_scale")) |slot| {
        try enc.setTensorReadOnly(act.x_scales, slot);
    } else if (comptime optBufSlot(root, "x_s")) |slot| {
        try enc.setTensorReadOnly(act.x_scales, slot);
    }
    switch (weight) {
        .i8_b256f => |w| {
            if (comptime optBufSlot(root, "w_q")) |slot| try enc.setTensorReadOnly(w.w_q, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint4l_g16, .hint4m_g32 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
            if (comptime optBufSlot(root, "mscales")) |slot| try enc.setTensorReadOnly(w.mscales, slot);
            if (comptime optBufSlot(root, "w_s")) |slot| try enc.setTensorReadOnly(w.w_s, slot);
        },
        .hint8_packed, .mxfp4_int8 => |w| {
            if (comptime optBufSlot(root, "w_packed")) |slot| try enc.setTensorReadOnly(w.w_packed, slot);
        },
        else => unreachable,
    }
    switch (epilogue_kind) {
        .grouped_bf16 => {
            try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
        },
        .weighted_scatter_f32 => {
            const s = epilogue.weighted_scatter_f32;
            try enc.setTensorReadOnly(s.scatter_indices, comptime bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(s.route_weights, comptime bufSlot(root, "route_weights"));
            try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
        },
        .det_i32_scatter => {
            const s = epilogue.det_i32_scatter;
            try enc.setTensorReadOnly(s.scatter_indices, comptime bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(s.route_weights, comptime bufSlot(root, "route_weights"));
            try enc.setTensor(s.y_hi, comptime bufSlot(root, "y_hi"));
            try enc.setTensor(s.y_ovf, comptime bufSlot(root, "y_ovf"));
            try enc.setTensor(s.y_row_ovf, comptime bufSlot(root, "y_row_ovf"));
            try enc.setTensor(y_out, comptime bufSlot(root, "y_acc"));
        },
        .det5_scatter => {
            const s = epilogue.det5_scatter;
            try enc.setTensorReadOnly(s.scatter_indices, comptime bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(s.route_weights, comptime bufSlot(root, "route_weights"));
            try enc.setTensor(s.ovf_idx, comptime bufSlot(root, "ovf_idx"));
            try enc.setTensor(s.ovf_val, comptime bufSlot(root, "ovf_val"));
            try enc.setTensor(s.ovf_cnt, comptime bufSlot(root, "ovf_cnt"));
            try enc.setTensor(y_out, comptime bufSlot(root, "y_acc"));
        },
    }
    try enc.setValue(NaxInt8MoeParams, &p, comptime paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .metrics = compiled.metrics };
}

/// Dispatch any supported composable INT8 NAX MoE grouped-GEMM graph.
pub fn encodeMoe(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    act: Int8ActSpec,
    weight: WeightSpec,
    epilogue: MoeEpilogueSpec,
    y_out: qs.Tensor,
    max_m_tiles_per_expert: u32,
) DispatchError!DispatchResult {
    switch (weight.format()) {
        .i8_b256f => switch (epilogue.kind()) {
            .grouped_bf16 => return encodeMoeCommon(comptime ownedEntry("nax_int8_moe_i8_b256f_bf16"), .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det_i32_scatter => return encodeMoeCommon(comptime ownedEntry("nax_int8_moe_i8_b256f_scatter_det_i32"), .det_i32_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det5_scatter => return encodeMoeCommon(comptime ownedEntry("nax_int8_moe_i8_b256f_scatter_det5"), .det5_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .weighted_scatter_f32 => return error.UnsupportedComposition,
        },
        .hint4l_g16 => switch (epilogue.kind()) {
            .grouped_bf16 => return encodeMoeCommon(comptime ownedEntry("nax_int8_moe_hint4l_g16_bf16"), .grouped_bf16, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det_i32_scatter => return encodeMoeCommon(comptime ownedEntry("nax_int8_moe_hint4l_g16_scatter_det_i32"), .det_i32_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .det5_scatter => return encodeMoeCommon(comptime ownedEntry("nax_int8_moe_hint4l_g16_scatter_det5"), .det5_scatter, dev, cache, enc, routing, act, weight, epilogue, y_out, max_m_tiles_per_expert),
            .weighted_scatter_f32 => return error.UnsupportedComposition,
        },
        else => return error.UnsupportedComposition,
    }
}

test "turbonax-nax-int8 generic_dispatch: every fusion_gen symbol comes from its single-owner graphs.GRAPHS entry" {
    const dispatched_ids = [_][]const u8{
        "nax_int8_gemm_i8_b256f_bf16",
        "nax_int8_gemm_hint4l_g16_bf16",
        "nax_int8_narrow_m16_bn64_bf16",
        "nax_int8_gemv_i8_b256f_m1_bf16",
        "nax_int8_gemv_i8_b256f_m2_bf16",
        "nax_int8_gemv_i8_b256f_m3_bf16",
        "nax_int8_gemv_i8_b256f_m4_bf16",
        "nax_int8_gemv_hint4l_g16_m1_bf16",
        "nax_int8_moe_i8_b256f_bf16",
        "nax_int8_moe_i8_b256f_scatter_det_i32",
        "nax_int8_moe_i8_b256f_scatter_det5",
        "nax_int8_moe_hint4l_g16_bf16",
        "nax_int8_moe_hint4l_g16_scatter_det_i32",
        "nax_int8_moe_hint4l_g16_scatter_det5",
    };
    inline for (dispatched_ids) |id| {
        const owned = comptime ownedEntry(id);
        comptime assertGraphOwnsBundle(owned.entry.graph, owned.bundle);
        try std.testing.expectEqualStrings("qs_fus__" ++ id, owned.bundle.fn_name_z);
    }

    // Served INT8 B256F GEMV M=1..4 must bind exact BM == m_rows from NaxInt8GemvCore.
    const gemv_ids = [_]struct { bm: u32, id: []const u8 }{
        .{ .bm = 1, .id = "nax_int8_gemv_i8_b256f_m1_bf16" },
        .{ .bm = 2, .id = "nax_int8_gemv_i8_b256f_m2_bf16" },
        .{ .bm = 3, .id = "nax_int8_gemv_i8_b256f_m3_bf16" },
        .{ .bm = 4, .id = "nax_int8_gemv_i8_b256f_m4_bf16" },
    };
    inline for (gemv_ids) |spec| {
        const owned = comptime ownedEntry(spec.id);
        const root = owned.entry.graph.single;
        try std.testing.expectEqualStrings("NaxInt8GemvCore", root.contract().cpp_symbol);
        try std.testing.expectEqual(spec.bm, owned.entry.gemv_tile.?.bm);
        try std.testing.expectEqual(@as(u32, if (spec.bm == 1) 2 else 8), owned.entry.gemv_tile.?.bn);
        try std.testing.expectEqual(@as(u32, if (spec.bm == 1) 1 else 4), owned.entry.gemv_tile.?.nsg);
        try std.testing.expectEqual(@as(u32, 0), comptime bufSlot(root, "x_in"));
        try std.testing.expectEqual(@as(u32, 1), comptime bufSlot(root, "w_q"));
        try std.testing.expectEqual(@as(u32, 2), comptime bufSlot(root, "w_s"));
        try std.testing.expectEqual(@as(u32, 3), comptime bufSlot(root, "y_out"));
        try std.testing.expectEqual(@as(u32, 4), comptime paramsSlot(root));
    }
}

test "turbonax-nax-int8 dispatch: zero defaults on all public contract structs" {
    inline for (.{
        PsoMetrics,
        OccupancyContract,
        Int8ActSpec,
        Int8B256Weight,
        Hint4Weight,
        PackedBlockWeight,
        MoeRoutingSpec,
        MoeScatterSpec,
        MoeDetI32ScatterSpec,
        DispatchResult,
        DenseScalars,
        DenseDims,
        MoeScalars,
        MoeDims,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "turbonax-nax-int8 dispatch: validatePsoOccupancy and psoMetrics real static TG SRAM" {
    const c4: OccupancyContract = .{ .required_tg_threads = 128, .required_simdgroups = 4, .max_static_tg_sram_bytes = 16384 };
    try validatePsoOccupancy(.{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 10752 }, c4);
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(.{ .max_total_threads_per_threadgroup = 1024, .thread_execution_width = 32, .static_tg_memory_bytes = 16385 }, c4));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{ .max_total_threads_per_threadgroup = 64, .thread_execution_width = 32, .static_tg_memory_bytes = 4096 }, c4));

    var dummy: u8 = 0;
    const pso_ok: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = 10752, .math_mode = .mlx_safe };
    const m_ok = psoMetrics(pso_ok, 4096);
    try std.testing.expectEqual(@as(u32, 10752), m_ok.static_tg_memory_bytes);
    try validatePsoOccupancy(m_ok, c4);

    // Over-ceiling PSO-reported SRAM fails closed even when fallback is under ceiling.
    const pso_over: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = 16385, .math_mode = .mlx_safe };
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(psoMetrics(pso_over, 4096), c4));

    // Plugin backend (`static_tg_memory_bytes == null`) uses graph constant and still enforces ceiling.
    const pso_plugin: qs.Pipeline = .{ .vt = undefined, .raw = @ptrCast(&dummy), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .mlx_safe };
    const m_plugin = psoMetrics(pso_plugin, 10752);
    try std.testing.expectEqual(@as(u32, 10752), m_plugin.static_tg_memory_bytes);
    try validatePsoOccupancy(m_plugin, c4);
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(psoMetrics(pso_plugin, 16385), c4));
}

test "turbonax-nax-int8 generic_dispatch: validateMoeDims refuses misaligned uint4/uint2 byte offsets" {
    const E: i32 = 2;
    const TA: i32 = 8;
    const K: i32 = 256;
    const N: i32 = 64;
    const NB: i32 = K / 256;
    const base_i8: op_contract.Facts(MoeArg) = .init(.{
        .expert_offsets = .{ .dtype = .uint32, .ndim = 1, .shape = .{ E + 1, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 1, .byte_offset = 0 },
        .token_indices = .{ .dtype = .uint32, .ndim = 1, .shape = .{ TA, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 2, .byte_offset = 0 },
        .x_in = .{ .dtype = .int8, .ndim = 2, .shape = .{ TA, K, 0, 0, 0, 0, 0, 0 }, .strides = .{ K, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 3, .byte_offset = 16 },
        .x_s = .{ .dtype = .float32, .ndim = 2, .shape = .{ NB, TA, 0, 0, 0, 0, 0, 0 }, .strides = .{ TA, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 4, .byte_offset = 0 },
        .w0 = .{ .dtype = .int8, .ndim = 2, .shape = .{ E * N, K, 0, 0, 0, 0, 0, 0 }, .strides = .{ K, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 5, .byte_offset = 32 },
        .w1 = .{ .dtype = .float32, .ndim = 2, .shape = .{ NB, E * N, 0, 0, 0, 0, 0, 0 }, .strides = .{ E * N, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 6, .byte_offset = 0 },
        .w2 = null,
        .scatter_indices = null,
        .route_weights = null,
        .y_out = .{ .dtype = .bfloat16, .ndim = 2, .shape = .{ TA, N, 0, 0, 0, 0, 0, 0 }, .strides = .{ N, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 9, .byte_offset = 0 },
        .y_hi = null,
        .y_ovf = null,
        .y_row_ovf = null,
        .ovf_idx = null,
        .ovf_val = null,
        .ovf_cnt = null,
    });
    const c_i8 = comptime moeContract(fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn);
    const sc_i8: MoeScalars = .{ .weight_format = .i8_b256f, .epilogue = .grouped_bf16, .max_m_tiles_per_expert = 1 };
    _ = try op_contract.validate(&c_i8, .metal, &base_i8, sc_i8);

    // Unaligned x_in (4B, 8B) refused fail-closed.
    for ([_]u64{ 1, 4, 8, 12 }) |bad_off| {
        var f_bad_x = base_i8;
        var xf = base_i8.get(.x_in).?;
        xf.byte_offset = bad_off;
        f_bad_x.set(.x_in, xf);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_i8, .metal, &f_bad_x, sc_i8));

        var f_bad_w = base_i8;
        var wf = base_i8.get(.w0).?;
        wf.byte_offset = bad_off;
        f_bad_w.set(.w0, wf);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_i8, .metal, &f_bad_w, sc_i8));
    }

    // Hint4l w_packed requires 8B alignment (uint2 loads).
    var base_h4 = base_i8;
    base_h4.set(.w0, .{ .dtype = .uint8, .ndim = 2, .shape = .{ E * N, K / 2, 0, 0, 0, 0, 0, 0 }, .strides = .{ K / 2, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 5, .byte_offset = 8 });
    base_h4.set(.w1, .{ .dtype = .uint64, .ndim = 2, .shape = .{ E * N, NB, 0, 0, 0, 0, 0, 0 }, .strides = .{ NB, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 6, .byte_offset = 0 });
    base_h4.set(.w2, .{ .dtype = .float32, .ndim = 2, .shape = .{ E * N, NB, 0, 0, 0, 0, 0, 0 }, .strides = .{ NB, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 7, .byte_offset = 0 });
    const c_h4 = comptime moeContract(fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn);
    const sc_h4: MoeScalars = .{ .weight_format = .hint4l_g16, .epilogue = .grouped_bf16, .max_m_tiles_per_expert = 1 };
    _ = try op_contract.validate(&c_h4, .metal, &base_h4, sc_h4);

    var bad_h4 = base_h4;
    var w4f = base_h4.get(.w0).?;
    w4f.byte_offset = 4;
    bad_h4.set(.w0, w4f);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_h4, .metal, &bad_h4, sc_h4));
}

test "turbonax-nax-int8 dispatch: Stage-2 scatter contracts accept y_rows = M <= ta (num_tokens) without 8x over-allocation" {
    const E: i32 = 4;
    const M: i32 = 8;
    const TA: i32 = 32; // M * topk (4)
    const K: i32 = 256;
    const N: i32 = 256;
    const NB: i32 = K / 256;

    const makeScatterFacts = struct {
        fn build(y_rows: i32, det5: bool) op_contract.Facts(MoeArg) {
            return .init(.{
                .expert_offsets = .{ .dtype = .uint32, .ndim = 1, .shape = .{ E + 1, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 1, .byte_offset = 0 },
                .token_indices = .{ .dtype = .uint32, .ndim = 1, .shape = .{ TA, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 2, .byte_offset = 0 },
                .x_in = .{ .dtype = .int8, .ndim = 2, .shape = .{ TA, K, 0, 0, 0, 0, 0, 0 }, .strides = .{ K, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 3, .byte_offset = 0 },
                .x_s = .{ .dtype = .float32, .ndim = 2, .shape = .{ NB, TA, 0, 0, 0, 0, 0, 0 }, .strides = .{ TA, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 4, .byte_offset = 0 },
                .w0 = .{ .dtype = .int8, .ndim = 2, .shape = .{ E * N, K, 0, 0, 0, 0, 0, 0 }, .strides = .{ K, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 5, .byte_offset = 0 },
                .w1 = .{ .dtype = .float32, .ndim = 2, .shape = .{ NB, E * N, 0, 0, 0, 0, 0, 0 }, .strides = .{ E * N, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 6, .byte_offset = 0 },
                .w2 = null,
                .scatter_indices = .{ .dtype = .uint32, .ndim = 1, .shape = .{ TA, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 7, .byte_offset = 0 },
                .route_weights = .{ .dtype = .float32, .ndim = 1, .shape = .{ TA, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 8, .byte_offset = 0 },
                .y_out = .{ .dtype = .int32, .ndim = 2, .shape = .{ y_rows, N, 0, 0, 0, 0, 0, 0 }, .strides = .{ N, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 9, .byte_offset = 0 },
                .y_hi = if (!det5) .{ .dtype = .int32, .ndim = 2, .shape = .{ y_rows, N, 0, 0, 0, 0, 0, 0 }, .strides = .{ N, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 10, .byte_offset = 0 } else null,
                .y_ovf = if (!det5) .{ .dtype = .uint32, .ndim = 1, .shape = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 11, .byte_offset = 0 } else null,
                .y_row_ovf = if (!det5) .{ .dtype = .uint32, .ndim = 1, .shape = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 12, .byte_offset = 0 } else null,
                .ovf_idx = if (det5) .{ .dtype = .uint32, .ndim = 1, .shape = .{ 262144, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 13, .byte_offset = 0 } else null,
                .ovf_val = if (det5) .{ .dtype = .int32, .ndim = 1, .shape = .{ 262144, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 14, .byte_offset = 0 } else null,
                .ovf_cnt = if (det5) .{ .dtype = .uint32, .ndim = 1, .shape = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .buffer_id = 15, .byte_offset = 0 } else null,
            });
        }
    }.build;

    const c_det2 = comptime moeContract(fusion_gen.nax_int8_moe_i8_b256f_scatter_det_i32_metal_fn);
    const f_det2_ok = makeScatterFacts(M, false);
    const v_det2 = try op_contract.validate(&c_det2, .metal, &f_det2_ok, .{ .weight_format = .i8_b256f, .epilogue = .det_i32_scatter, .max_m_tiles_per_expert = 1 });
    try std.testing.expectEqual(@as(u32, TA), v_det2.dims.num_tokens);

    const f_det2_bad = makeScatterFacts(TA + 1, false);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_det2, .metal, &f_det2_bad, .{ .weight_format = .i8_b256f, .epilogue = .det_i32_scatter, .max_m_tiles_per_expert = 1 }));

    const c_det5 = comptime moeContract(fusion_gen.nax_int8_moe_i8_b256f_scatter_det5_metal_fn);
    const f_det5_ok = makeScatterFacts(M, true);
    const v_det5 = try op_contract.validate(&c_det5, .metal, &f_det5_ok, .{ .weight_format = .i8_b256f, .epilogue = .det5_scatter, .max_m_tiles_per_expert = 1 });
    try std.testing.expectEqual(@as(u32, TA), v_det5.dims.num_tokens);
}

test "turbonax-nax-int8 generic_dispatch: narrow_m16_bn64 refuses N % 64 != 0 with message naming N and 64 (#145)" {
    const makeDenseFacts = struct {
        fn build(m: i32, n: i32, k: i32) op_contract.Facts(Arg) {
            const nb: i32 = @divExact(k, 256);
            return .init(.{
                .x_in = .{ .dtype = .int8, .ndim = 2, .shape = .{ m, k, 0, 0, 0, 0, 0, 0 }, .strides = .{ k, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 1, .byte_offset = 0 },
                .x_s = .{ .dtype = .float32, .ndim = 2, .shape = .{ nb, m, 0, 0, 0, 0, 0, 0 }, .strides = .{ m, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 2, .byte_offset = 0 },
                .w0 = .{ .dtype = .int8, .ndim = 2, .shape = .{ n, k, 0, 0, 0, 0, 0, 0 }, .strides = .{ k, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 3, .byte_offset = 0 },
                .w1 = .{ .dtype = .float32, .ndim = 2, .shape = .{ nb, n, 0, 0, 0, 0, 0, 0 }, .strides = .{ n, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 4, .byte_offset = 0 },
                .w2 = null,
                .epi = null,
                .y_out = .{ .dtype = .bfloat16, .ndim = 2, .shape = .{ m, n, 0, 0, 0, 0, 0, 0 }, .strides = .{ n, 1, 0, 0, 0, 0, 0, 0 }, .buffer_id = 5, .byte_offset = 0 },
            });
        }
    }.build;

    const c_narrow = comptime denseContract(fusion_gen.nax_int8_narrow_m16_bn64_bf16_metal_fn);
    const c_dense = comptime denseContract(fusion_gen.nax_int8_gemm_i8_b256f_bf16_metal_fn);

    // Non-multiples of 64 MUST fail closed with a message naming both N and 64.
    for ([_]i32{ 1, 32, 63, 65, 80, 127 }) |bad_n| {
        const f = makeDenseFacts(4, bad_n, 256);
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_narrow, .metal, &f, .{
            .weight_format = .i8_b256f,
            .epilogue = .none,
            .is_gemv = false,
            .n_multiple = 64,
        }));
        const ref = takeLastDenseRefusal() orelse return error.TestUnexpectedResult;
        const msg = ref.message();
        var n_tok_buf: [24]u8 = undefined;
        const n_tok = try std.fmt.bufPrint(&n_tok_buf, "N={d}", .{bad_n});
        try std.testing.expect(std.mem.indexOf(u8, msg, n_tok) != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "64") != null);
        try std.testing.expect(takeLastDenseRefusal() == null);

        // Sibling `dense_bm64` (`n_multiple = 1`) accepts non-multiples of 64 cleanly.
        const v_dense = try op_contract.validate(&c_dense, .metal, &f, .{
            .weight_format = .i8_b256f,
            .epilogue = .none,
            .is_gemv = false,
            .n_multiple = 1,
        });
        try std.testing.expectEqual(@as(u32, @intCast(bad_n)), v_dense.dims.n);
        try std.testing.expect(takeLastDenseRefusal() == null);
    }

    // Multiples of 64 pass cleanly for `narrow_m16_bn64`.
    for ([_]i32{ 64, 128, 256 }) |ok_n| {
        const f = makeDenseFacts(4, ok_n, 256);
        const v = try op_contract.validate(&c_narrow, .metal, &f, .{
            .weight_format = .i8_b256f,
            .epilogue = .none,
            .is_gemv = false,
            .n_multiple = 64,
        });
        try std.testing.expectEqual(@as(u32, @intCast(ok_n)), v.dims.n);
        try std.testing.expect(takeLastDenseRefusal() == null);
    }

    // `n_multiple == 0` fails closed.
    const f_ok = makeDenseFacts(4, 64, 256);
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&c_narrow, .metal, &f_ok, .{
        .weight_format = .i8_b256f,
        .epilogue = .none,
        .is_gemv = false,
        .n_multiple = 0,
    }));
}
