// SPDX-License-Identifier: Apache-2.0
//! Shared Served-Dispatch GPU Gate Harness (Mutant Runner, Guarded Buffers, Speed Gate, & Branch-Tracked Inputs).
//!
//! Single-owner test infrastructure shared across TurboNAX v2 per-row GPU verification gates:
//!   1. `GuardedTensor`: allocates `+ GUARD_ELEMS` tail elements filled with distinct V1/V2
//!      (and secondary alt-V2) non-zero sentinels across all gate dtypes (`uint32`, `int32`,
//!      `bfloat16`, `float32`, `int8`, `uint8`), verifies bit-exact prefixes, verifies every
//!      unwritten logical slot stays at its active sentinel, and verifies every guard tail stays
//!      untouched.
//!   2. Core-math GPU mutant runner (`runGpuMutantSuite` — sole public runner entry):
//!        - Rejects empty/no-op patches and requires exactly 1 match counting overlapping hits
//!          (`indexOfPos(pos + 1)`).
//!        - Rejects duplicate `MutantSiteClass` entries in a suite, duplicate output indices,
//!          overlapping `killed_outputs` vs `unchanged_outputs`, and `OutputPair`s setting both
//!          `written_mask` and `written_elems`.
//!        - Runs TWO mandatory unmutated positive controls (primary V2 sentinel fill + alt V2
//!          sentinel fill, closing single-sentinel blind spots and verifying determinism) checking
//!          ALL outputs (written prefix/mask, unwritten logical slots, and guard tails) before
//!          any mutant.
//!        - Counts kills strictly on cells written by BOTH v1 (`!= V1_SENTINEL`) and the mutant
//!          (`!= V2_SENTINEL`) where values differ; requires every listed `OutputKillReq` to meet
//!          its own `min_kills` independently. A no-write / failed launch yields 0 kills and fails
//!          with `error.MutantSurvived`.
//!   3. `BranchTracker(Enum)` + shared router-logit (`bf16`/`f32`) and route-index (`u32`)
//!      input generators & strict buffer auditors:
//!        - Generators plant every required edge branch without background dilution.
//!        - Auditors inspect the actual generated buffer (rank < nk for router boundary experts,
//!          non-uniform row for top-K ties, hotness `c >= hot_thresh` for all hot-tile branches,
//!          active `c > 0` for `cold_exact_thresh_m1`, planted pair `20`/`25` for count ties)
//!          and `assertAllReached` fails closed at `0`.
//!   4. Standard per-row speed gate interface (`SpeedGate`, `GateConfig`, `GateRow`,
//!      `GateVerdict`, `ParityBuffer`, `runStandardSpeedRow`, `runStandardSubmitRow`,
//!      `runStandardSingleSubmitRow`, `initSpeedGate`, `doneSpeedGate`): delegates 100% of
//!      GPU timing, warm-up, auto-batching, multi-round A-A noise enforcement (`<= 0.5%`),
//!      same-buffer 0-ULP parity, and per-row fail-beyond-noise verdicts to the external
//!      `microbench_core` module (`-Dmicrobench=<dir>`). Fails closed with
//!      `error.MicrobenchRequired` when `-Dmicrobench` is not supplied.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
pub const served_table = @import("generated_served_dispatch_table.zig");

/// True when built with `-Dmicrobench=<dir>` providing the canonical `microbench_core` timer.
pub const has_microbench: bool = !@hasDecl(mb, "available");

/// Convert a TSV-generated `served_table.MathMode` to `qs.MathMode`.
pub fn toQsMathMode(m: served_table.MathMode) qs.MathMode {
    return switch (m) {
        .mlx_safe => .mlx_safe,
        .fast => .fast,
        .precise => .precise,
    };
}

/// Look up the served `qs.MathMode` for a v2 graph ID from the TSV-generated table.
/// Fails closed if the graph is absent from the TSV or has conflicting modes.
pub fn servedMathModeForV2Graph(v2_graph: []const u8) !qs.MathMode {
    const m = (try served_table.mathModeForV2Graph(v2_graph)) orelse return error.UnknownServedV2Graph;
    return toQsMathMode(m);
}

/// Look up the served `qs.MathMode` for a TSV `BASE_NAME`.
pub fn servedMathModeForBaseName(base_name: []const u8) !qs.MathMode {
    return toQsMathMode(try served_table.mathModeForBaseName(base_name));
}

/// Look up the served `qs.MathMode` for an exact recorded TSV `PIPELINE`.
pub fn servedMathModeForPipeline(pipeline: []const u8) !qs.MathMode {
    return toQsMathMode(try served_table.mathModeForPipeline(pipeline));
}

/// Look up the served `qs.MathMode` across all recorded TSV rows matching `prefix`.
pub fn servedMathModeForPipelinePrefix(prefix: []const u8) !qs.MathMode {
    return toQsMathMode(try served_table.mathModeForPipelinePrefix(prefix));
}

/// Look up the served `qs.MathMode` by 1-based TSV `record_line`.
pub fn servedMathModeForRecordLine(record_line: u32) !qs.MathMode {
    return toQsMathMode(try served_table.mathModeForRecordLine(record_line));
}

/// Look up the served `qs.MathMode` for a custom-kernel base name, falling back to
/// `"qs_ck_" ++ name ++ "_"` pipeline prefix for >255-char pipelines whose TSV
/// `BASE_NAME` column is `"<builtin>"`. Fails closed if absent or conflicting.
pub fn servedMathModeForKernelName(name: []const u8) !qs.MathMode {
    if (served_table.mathModeForBaseName(name)) |m| {
        return toQsMathMode(m);
    } else |err| switch (err) {
        error.UnknownServedBaseName => {
            var pfx_buf: [256]u8 = undefined;
            const pfx = std.fmt.bufPrint(&pfx_buf, "qs_ck_{s}_", .{name}) catch return error.UnknownServedPipeline;
            return toQsMathMode(try served_table.mathModeForPipelinePrefix(pfx));
        },
        else => return err,
    }
}

pub const GUARD_ELEMS: usize = 256;

pub const SENTINEL_U32_V1: u32 = 0x5A5A5A5A;
pub const SENTINEL_U32_V2: u32 = 0xA5A5A5A5;
pub const SENTINEL_U32_V2_ALT: u32 = 0x3C3C3C3C;

pub const SENTINEL_I32_V1: i32 = @bitCast(SENTINEL_U32_V1);
pub const SENTINEL_I32_V2: i32 = @bitCast(SENTINEL_U32_V2);
pub const SENTINEL_I32_V2_ALT: i32 = @bitCast(SENTINEL_U32_V2_ALT);

pub const SENTINEL_BF16_V1: u16 = 0x5A5A;
pub const SENTINEL_BF16_V2: u16 = 0xA5A5;
pub const SENTINEL_BF16_V2_ALT: u16 = 0x3C3C;

// Distinct quiet-NaN bit patterns so any uninitialized float32 cell is unambiguous.
pub const SENTINEL_F32_BITS_V1: u32 = 0x7FC15A5A;
pub const SENTINEL_F32_BITS_V2: u32 = 0x7FC2A5A5;
pub const SENTINEL_F32_BITS_V2_ALT: u32 = 0x7FC33C3C;

pub const SENTINEL_U8_V1: u8 = 0x5A;
pub const SENTINEL_U8_V2: u8 = 0xA5;
pub const SENTINEL_U8_V2_ALT: u8 = 0x3C;

pub const SENTINEL_I8_V1: i8 = @bitCast(SENTINEL_U8_V1);
pub const SENTINEL_I8_V2: i8 = @bitCast(SENTINEL_U8_V2);
pub const SENTINEL_I8_V2_ALT: i8 = @bitCast(SENTINEL_U8_V2_ALT);

/// Canonical planted expert IDs used by `fillRouteInds` and verified by `auditRouteInds`.
pub const PLANTED_EXP_HOT_EXACT: u32 = 11;
pub const PLANTED_EXP_COLD_M1: u32 = 13;
pub const PLANTED_EXP_TIE_A: u32 = 20;
pub const PLANTED_EXP_TIE_B: u32 = 25;
pub const PLANTED_EXP_FULL_TILE: u32 = 7;
pub const PLANTED_EXP_PARTIAL_MULTI: u32 = 0;

// ============================================================================
// Standard Per-Row Speed Gate Interface (delegates to external microbench_core)
// ============================================================================

pub const ParityBuffer = if (has_microbench) mb.ParityBuffer else struct {
    name: []const u8,
    bytes: []u8,
};

pub fn parityBuffer(name: []const u8, t: qs.Tensor) ParityBuffer {
    const ptr: [*]u8 = @ptrCast(t.hostPtr().?);
    return .{ .name = name, .bytes = ptr[0..t.nbytes()] };
}

pub const ParityOpts = if (has_microbench) mb.ParityOpts else struct {
    sentinel_a: u8 = 0xAA,
    sentinel_b: u8 = 0x55,
};

pub const GateConfig = if (has_microbench) mb.GateConfig else struct {
    rounds: usize = 7,
    max_noise: f64 = 0.005,
    min_cb_ns: f64 = 1_000_000.0,
    initial_batch: usize = 1,
    max_batch: usize = 4096,
    max_noise_retries: usize = 2,
    parity_opts: ParityOpts = .{},
};

pub const GateVerdict = if (has_microbench) mb.GateVerdict else enum {
    pass,
    fail_regression,
    invalid_noise,
    fail_parity,
    invalid_timing,
};

pub const GateRow = if (has_microbench) mb.GateRow else struct {
    label: []const u8,
    old_ns: f64,
    new_ns: f64,
    diff_ns: f64,
    median_loss: f64,
    noise: f64,
    max_noise: f64,
    old_iqr_frac: f64,
    new_iqr_frac: f64,
    batch: usize,
    rounds: usize,
    attempts: usize,
    verdict: GateVerdict,
};

const StubSpeedGate = struct {
    rows_recorded: usize = 0,
    passed_rows: usize = 0,
    failed_rows: usize = 0,
    invalid_noise_rows: usize = 0,
    parity_failed_rows: usize = 0,
    invalid_timing_rows: usize = 0,
    worst_loss: f64 = -std.math.inf(f64),
    worst_noise: f64 = 0.0,
    quiet: bool = false,

    pub fn record(self: *@This(), r: GateRow) GateVerdict {
        self.rows_recorded += 1;
        return r.verdict;
    }

    pub fn recordParityFailure(self: *@This(), _: []const u8) GateVerdict {
        self.rows_recorded += 1;
        self.parity_failed_rows += 1;
        return .fail_parity;
    }

    pub fn finish(_: *const @This(), _: usize, _: []const u8) error{MicrobenchRequired}!void {
        return error.MicrobenchRequired;
    }
};

/// Standalone per-row speed gate wrapper.
///
/// Enforces a compile-time non-zero `expected_rows` on `finish()` so passing a runtime
/// counter (such as `rows_recorded` or `timed_rows`) is a compile error rather than a
/// silent tautology when rows stop being timed.
pub const SpeedGate = struct {
    const Inner = if (has_microbench) mb.SpeedGate else StubSpeedGate;

    inner: Inner = .{},
    quiet: bool = false,

    pub fn record(self: *SpeedGate, r: GateRow) GateVerdict {
        self.inner.quiet = self.quiet;
        return self.inner.record(r);
    }

    pub fn recordParityFailure(self: *SpeedGate, label: []const u8) GateVerdict {
        self.inner.quiet = self.quiet;
        return self.inner.recordParityFailure(label);
    }

    pub fn finish(
        self: *const SpeedGate,
        comptime expected_rows: usize,
        suite_label: []const u8,
    ) !void {
        comptime {
            if (expected_rows == 0) @compileError("SpeedGate.finish requires comptime expected_rows > 0");
        }
        if (comptime !has_microbench) return error.MicrobenchRequired;
        var copy = self.inner;
        copy.quiet = self.quiet;
        return copy.finish(expected_rows, suite_label);
    }
};

/// Asserts in both parity and timing modes that a gate visited the exact compile-time
/// non-zero `expected_shapes` count. Fails at compile time if `expected_shapes == 0` or
/// is not comptime-known, so a drifted filter cannot silently pass as `expectEqual(0, 0)`.
pub fn expectVisitedShapes(comptime expected_shapes: usize, visited_shapes: usize) !void {
    comptime {
        if (expected_shapes == 0) @compileError("expectVisitedShapes requires comptime expected_shapes > 0");
    }
    try std.testing.expectEqual(expected_shapes, visited_shapes);
}

var speed_gate_depth: usize = 0;

/// Initializes the canonical GPU timer ledger for a speed gate test (re-entrant across nested gates).
/// Fails closed with `error.MicrobenchRequired` when built without `-Dmicrobench=<dir>`.
pub fn initSpeedGate() !void {
    if (comptime !has_microbench) return error.MicrobenchRequired;
    if (speed_gate_depth == 0) {
        if (!mb.init()) return error.MicrobenchUnavailable;
    }
    speed_gate_depth += 1;
}

/// Decrements nesting depth on early error unwinding without masking the primary error.
pub fn unwindSpeedGate() void {
    if (speed_gate_depth > 0) speed_gate_depth -= 1;
}

/// Closes the canonical GPU timer ledger (fails if nothing was timed).
pub fn doneSpeedGate() !void {
    if (comptime !has_microbench) return error.MicrobenchRequired;
    if (speed_gate_depth == 0) return;
    speed_gate_depth -= 1;
    if (speed_gate_depth == 0) {
        try mb.done();
    }
}

/// The case of a paired gate whose `label` is in `TNX_PAIRED_CASE`. A process times one case, because
/// `PairedGate.build` makes every program of the process before the first row is timed. Run it with
/// `TNX_PAIRED_CASE=<label> python3 <microbench>/paired.py --suites 1 --logs <new dir> -- <gate program>`.
pub fn pairedCase(comptime Case: type, cases: []const Case) !Case {
    const wanted: []const u8 = if (std.c.getenv("TNX_PAIRED_CASE")) |w| std.mem.span(w) else "";
    for (cases) |c| {
        if (std.mem.eql(u8, c.label, wanted)) return c;
    }
    std.debug.print("TNX_PAIRED_CASE is \"{s}\"; the cases are:\n", .{wanted});
    for (cases) |c| std.debug.print("  {s}\n", .{c.label});
    return error.UnknownPairedCase;
}

/// Runs one per-row speed check where both arms encode onto a `*qs.Encoder`. Automatically batches
/// `batch` dispatches into one Metal command buffer (with buffer memory barriers between dispatches)
/// until CB GPU busy time reaches `cfg.min_cb_ns`, verifies optional same-buffer 0-ULP parity,
/// measures mixed multi-round A-A noise (`<= 0.5%`) and A-B loss through `microbench_core`, and
/// records the standalone row verdict on `gate`.
pub fn runStandardSpeedRow(
    allocator: std.mem.Allocator,
    gate: *SpeedGate,
    qs_ctx: *qs.Context,
    label: []const u8,
    ctx: anytype,
    comptime encode_old: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    comptime encode_new: fn (@TypeOf(ctx), *qs.Encoder) anyerror!void,
    parity_outputs: []const ParityBuffer,
    cfg: GateConfig,
) !GateRow {
    if (comptime !has_microbench) return error.MicrobenchRequired;
    const Ctx = @TypeOf(ctx);
    const W = struct {
        qs_ctx: *qs.Context,
        inner: Ctx,

        fn runArm(w: *@This(), comptime enc_fn: fn (Ctx, *qs.Encoder) anyerror!void, batch: usize) anyerror!void {
            var cb = try w.qs_ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            for (0..batch) |k| {
                try enc_fn(w.inner, &enc);
                if (k + 1 < batch) enc.memoryBarrierBuffers();
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        fn runOld(w: *@This(), batch: usize) anyerror!void {
            return w.runArm(encode_old, batch);
        }
        fn runNew(w: *@This(), batch: usize) anyerror!void {
            return w.runArm(encode_new, batch);
        }
    };
    var w: W = .{ .qs_ctx = qs_ctx, .inner = ctx };
    const row = try mb.timePairGatedBatchedSubmit(allocator, label, &w, W.runOld, W.runNew, parity_outputs, cfg);
    _ = gate.record(row);
    return row;
}

/// Runs one per-row speed check for arms that submit their own batched command buffer(s)
/// (`submit_old_batch(ctx, batch)` / `submit_new_batch(ctx, batch)`).
pub fn runStandardSubmitRow(
    allocator: std.mem.Allocator,
    gate: *SpeedGate,
    label: []const u8,
    ctx: anytype,
    comptime submit_old_batch: fn (@TypeOf(ctx), usize) anyerror!void,
    comptime submit_new_batch: fn (@TypeOf(ctx), usize) anyerror!void,
    parity_outputs: []const ParityBuffer,
    cfg: GateConfig,
) !GateRow {
    if (comptime !has_microbench) return error.MicrobenchRequired;
    const row = try mb.timePairGatedBatchedSubmit(allocator, label, ctx, submit_old_batch, submit_new_batch, parity_outputs, cfg);
    _ = gate.record(row);
    return row;
}

/// Convenience wrapper for multi-CB / unbatched submit arms (`batch = 1`, `min_cb_ns = 0`).
pub fn runStandardSingleSubmitRow(
    allocator: std.mem.Allocator,
    gate: *SpeedGate,
    label: []const u8,
    ctx: anytype,
    comptime submit_old: fn (@TypeOf(ctx)) anyerror!void,
    comptime submit_new: fn (@TypeOf(ctx)) anyerror!void,
    parity_outputs: []const ParityBuffer,
    cfg: GateConfig,
) !GateRow {
    if (comptime !has_microbench) return error.MicrobenchRequired;
    const row = try mb.timePairGatedSubmit(allocator, label, ctx, submit_old, submit_new, parity_outputs, cfg);
    _ = gate.record(row);
    return row;
}

/// Same-buffer 0-ULP parity check via `microbench_core` (fails closed without `-Dmicrobench`).
pub fn verifySameBufferParitySubmit(
    allocator: std.mem.Allocator,
    ctx: anytype,
    comptime run_a: fn (@TypeOf(ctx)) anyerror!void,
    comptime run_b: fn (@TypeOf(ctx)) anyerror!void,
    outputs: []const ParityBuffer,
    label: []const u8,
    opts: ParityOpts,
) !void {
    if (comptime !has_microbench) return error.MicrobenchRequired;
    return mb.verifySameBufferParitySubmit(allocator, ctx, run_a, run_b, outputs, label, opts);
}

pub fn splitmix64(x: u64) u64 {
    var z = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return 0x7FC0;
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

pub fn bf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn fillDeterministicBf16(dst: []u16, seed: u64, scale: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = f32ToBf16Bits(u * scale);
    }
}

pub fn fillDeterministicF32(dst: []f32, seed: u64, scale: f32) void {
    for (dst, 0..) |*slot, i| {
        const r = splitmix64(seed +% @as(u64, @intCast(i)));
        const u: f32 = @as(f32, @floatFromInt(r & 0xFFFF)) / 32768.0 - 1.0;
        slot.* = u * scale;
    }
}

// ============================================================================
// 1. Guarded Buffers, Bitwise Comparisons, & Unwritten-Slot Verification
// ============================================================================

pub const SentinelKind = enum {
    primary,
    alt,
};

pub const GuardedTensor = struct {
    raw: qs.Tensor,
    view: qs.Tensor,
    elems: usize,
    dtype: qs.DType,
    is_v2: bool,

    pub fn resetSentinel(self: GuardedTensor) !void {
        try self.resetSentinelWith(.primary);
    }

    pub fn resetSentinelWith(self: GuardedTensor, kind: SentinelKind) !void {
        switch (self.dtype) {
            .bfloat16, .float16 => @memset(self.raw.hostSlice(u16).?, if (!self.is_v2) SENTINEL_BF16_V1 else if (kind == .alt) SENTINEL_BF16_V2_ALT else SENTINEL_BF16_V2),
            .uint32 => @memset(self.raw.hostSlice(u32).?, if (!self.is_v2) SENTINEL_U32_V1 else if (kind == .alt) SENTINEL_U32_V2_ALT else SENTINEL_U32_V2),
            .int32 => @memset(self.raw.hostSlice(i32).?, if (!self.is_v2) SENTINEL_I32_V1 else if (kind == .alt) SENTINEL_I32_V2_ALT else SENTINEL_I32_V2),
            .float32 => @memset(self.raw.hostSlice(u32).?, if (!self.is_v2) SENTINEL_F32_BITS_V1 else if (kind == .alt) SENTINEL_F32_BITS_V2_ALT else SENTINEL_F32_BITS_V2),
            .int8 => @memset(self.raw.hostSlice(i8).?, if (!self.is_v2) SENTINEL_I8_V1 else if (kind == .alt) SENTINEL_I8_V2_ALT else SENTINEL_I8_V2),
            .uint8 => @memset(self.raw.hostSlice(u8).?, if (!self.is_v2) SENTINEL_U8_V1 else if (kind == .alt) SENTINEL_U8_V2_ALT else SENTINEL_U8_V2),
            else => return error.UnsupportedDType,
        }
    }

    /// Fills the guard tail with the active sentinel (`primary` or `alt`) and zeros `0..self.elems`,
    /// for atomic/scatter outputs that require zero-initialized logical storage before launch.
    pub fn resetZeroPrefixWith(self: GuardedTensor, kind: SentinelKind) !void {
        try self.resetSentinelWith(kind);
        switch (self.dtype) {
            .bfloat16 => @memset(self.raw.hostSlice(u16).?[0..self.elems], 0),
            .uint32 => @memset(self.raw.hostSlice(u32).?[0..self.elems], 0),
            .int32 => @memset(self.raw.hostSlice(i32).?[0..self.elems], 0),
            .float32 => @memset(self.raw.hostSlice(u32).?[0..self.elems], 0),
            .int8 => @memset(self.raw.hostSlice(i8).?[0..self.elems], 0),
            .uint8 => @memset(self.raw.hostSlice(u8).?[0..self.elems], 0),
            else => return error.UnsupportedDType,
        }
    }
};

pub fn allocGuardedTensor(
    arena: *qs.Arena,
    logical_shape: []const i32,
    dtype: qs.DType,
    is_v2: bool,
) !GuardedTensor {
    var elems: usize = 1;
    for (logical_shape) |d| {
        if (d < 0) return error.InvalidShape;
        elems *= @intCast(d);
    }
    const total = elems + GUARD_ELEMS;
    const raw = try arena.allocTensor(&.{@intCast(total)}, dtype);
    var view = try qs.Tensor.initContiguous(raw.mtlBuf(), raw.byteOffset(), raw.hostPtr(), logical_shape, dtype);
    view.owner = raw.owner;
    const gt: GuardedTensor = .{
        .raw = raw,
        .view = view,
        .elems = elems,
        .dtype = dtype,
        .is_v2 = is_v2,
    };
    try gt.resetSentinel();
    return gt;
}

fn checkGuardTailSlice(comptime T: type, full_raw: []const T, logical_elems: usize, sentinel: T) !void {
    if (full_raw.len < logical_elems) return error.GuardTailCorrupted;
    for (full_raw[logical_elems..]) |v| {
        if (v != sentinel) return error.GuardTailCorrupted;
    }
}

pub fn assertGuardTailUntouched(gt: GuardedTensor) !void {
    return assertGuardTailUntouchedWith(gt, .primary);
}

fn assertGuardTailUntouchedWith(gt: GuardedTensor, v2_kind: SentinelKind) !void {
    switch (gt.dtype) {
        .bfloat16, .float16 => try checkGuardTailSlice(u16, gt.raw.hostSlice(u16).?, gt.elems, if (!gt.is_v2) SENTINEL_BF16_V1 else if (v2_kind == .alt) SENTINEL_BF16_V2_ALT else SENTINEL_BF16_V2),
        .uint32 => try checkGuardTailSlice(u32, gt.raw.hostSlice(u32).?, gt.elems, if (!gt.is_v2) SENTINEL_U32_V1 else if (v2_kind == .alt) SENTINEL_U32_V2_ALT else SENTINEL_U32_V2),
        .int32 => try checkGuardTailSlice(i32, gt.raw.hostSlice(i32).?, gt.elems, if (!gt.is_v2) SENTINEL_I32_V1 else if (v2_kind == .alt) SENTINEL_I32_V2_ALT else SENTINEL_I32_V2),
        .float32 => try checkGuardTailSlice(u32, gt.raw.hostSlice(u32).?, gt.elems, if (!gt.is_v2) SENTINEL_F32_BITS_V1 else if (v2_kind == .alt) SENTINEL_F32_BITS_V2_ALT else SENTINEL_F32_BITS_V2),
        .int8 => try checkGuardTailSlice(i8, gt.raw.hostSlice(i8).?, gt.elems, if (!gt.is_v2) SENTINEL_I8_V1 else if (v2_kind == .alt) SENTINEL_I8_V2_ALT else SENTINEL_I8_V2),
        .uint8 => try checkGuardTailSlice(u8, gt.raw.hostSlice(u8).?, gt.elems, if (!gt.is_v2) SENTINEL_U8_V1 else if (v2_kind == .alt) SENTINEL_U8_V2_ALT else SENTINEL_U8_V2),
        else => return error.UnsupportedDType,
    }
}

fn compareSlicesPrefixAndUnwritten(
    comptime T: type,
    v1_raw: []const T,
    v2_raw: []const T,
    logical_elems: usize,
    written_elems: usize,
    v1_sentinel: T,
    v2_sentinel: T,
    label: []const u8,
) !usize {
    if (written_elems > logical_elems) return error.InvalidWrittenLength;
    if (v1_raw.len < logical_elems or v2_raw.len < logical_elems) return error.GuardTailCorrupted;
    var mis: usize = 0;
    for (0..written_elems) |idx| {
        if (v1_raw[idx] != v2_raw[idx]) {
            if (mis < 3) {
                std.debug.print("  [MISMATCH {s}] idx={d} v1={any} v2={any}\n", .{ label, idx, v1_raw[idx], v2_raw[idx] });
            }
            mis += 1;
        }
    }
    for (written_elems..logical_elems) |idx| {
        if (v1_raw[idx] != v1_sentinel or v2_raw[idx] != v2_sentinel) {
            std.debug.print(
                "  [UNWRITTEN-SLOT {s}] idx={d} v1={any} (want {any}) v2={any} (want {any})\n",
                .{ label, idx, v1_raw[idx], v1_sentinel, v2_raw[idx], v2_sentinel },
            );
            return error.UnwrittenLogicalSlotModified;
        }
    }
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, v2_raw, logical_elems, v2_sentinel);
    return mis;
}

fn compareSlicesMaskedAndUnwritten(
    comptime T: type,
    v1_raw: []const T,
    v2_raw: []const T,
    logical_elems: usize,
    written_mask: []const bool,
    v1_sentinel: T,
    v2_sentinel: T,
    label: []const u8,
) !usize {
    if (written_mask.len != logical_elems) return error.InvalidWrittenMask;
    if (v1_raw.len < logical_elems or v2_raw.len < logical_elems) return error.GuardTailCorrupted;
    var mis: usize = 0;
    for (0..logical_elems) |idx| {
        if (written_mask[idx]) {
            if (v1_raw[idx] != v2_raw[idx]) {
                if (mis < 3) {
                    std.debug.print("  [MISMATCH {s}] idx={d} v1={any} v2={any}\n", .{ label, idx, v1_raw[idx], v2_raw[idx] });
                }
                mis += 1;
            }
        } else {
            if (v1_raw[idx] != v1_sentinel or v2_raw[idx] != v2_sentinel) {
                std.debug.print(
                    "  [UNWRITTEN-SLOT {s}] idx={d} v1={any} (want {any}) v2={any} (want {any})\n",
                    .{ label, idx, v1_raw[idx], v1_sentinel, v2_raw[idx], v2_sentinel },
                );
                return error.UnwrittenLogicalSlotModified;
            }
        }
    }
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, v2_raw, logical_elems, v2_sentinel);
    return mis;
}

fn compareSlicesPrefixZeroInit(
    comptime T: type,
    v1_raw: []const T,
    v2_raw: []const T,
    logical_elems: usize,
    written_elems: usize,
    v1_sentinel: T,
    v2_sentinel: T,
    label: []const u8,
) !usize {
    if (written_elems > logical_elems) return error.InvalidWrittenLength;
    if (v1_raw.len < logical_elems or v2_raw.len < logical_elems) return error.GuardTailCorrupted;
    var mis: usize = 0;
    for (0..written_elems) |idx| {
        if (v1_raw[idx] != v2_raw[idx]) {
            if (mis < 3) {
                std.debug.print("  [MISMATCH {s}] idx={d} v1={any} v2={any}\n", .{ label, idx, v1_raw[idx], v2_raw[idx] });
            }
            mis += 1;
        }
    }
    for (written_elems..logical_elems) |idx| {
        if (v1_raw[idx] != 0 or v2_raw[idx] != 0) {
            std.debug.print(
                "  [UNWRITTEN-SLOT {s}] idx={d} v1={any} v2={any} (want 0)\n",
                .{ label, idx, v1_raw[idx], v2_raw[idx] },
            );
            return error.UnwrittenLogicalSlotModified;
        }
    }
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, v2_raw, logical_elems, v2_sentinel);
    return mis;
}

fn compareSlicesMaskedZeroInit(
    comptime T: type,
    v1_raw: []const T,
    v2_raw: []const T,
    logical_elems: usize,
    written_mask: []const bool,
    v1_sentinel: T,
    v2_sentinel: T,
    label: []const u8,
) !usize {
    if (written_mask.len != logical_elems) return error.InvalidWrittenMask;
    if (v1_raw.len < logical_elems or v2_raw.len < logical_elems) return error.GuardTailCorrupted;
    var mis: usize = 0;
    for (0..logical_elems) |idx| {
        if (written_mask[idx]) {
            if (v1_raw[idx] != v2_raw[idx]) {
                if (mis < 3) {
                    std.debug.print("  [MISMATCH {s}] idx={d} v1={any} v2={any}\n", .{ label, idx, v1_raw[idx], v2_raw[idx] });
                }
                mis += 1;
            }
        } else {
            if (v1_raw[idx] != 0 or v2_raw[idx] != 0) {
                std.debug.print(
                    "  [UNWRITTEN-SLOT {s}] idx={d} v1={any} v2={any} (want 0)\n",
                    .{ label, idx, v1_raw[idx], v2_raw[idx] },
                );
                return error.UnwrittenLogicalSlotModified;
            }
        }
    }
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, v2_raw, logical_elems, v2_sentinel);
    return mis;
}

fn assertPrefixZeroInitWith(
    v1: GuardedTensor,
    v2: GuardedTensor,
    written_elems: usize,
    v2_kind: SentinelKind,
    label: []const u8,
) !usize {
    if (v1.elems != v2.elems or v1.dtype != v2.dtype) return error.GuardedShapeMismatch;
    if (v1.is_v2 or !v2.is_v2) return error.GuardedArmMismatch;
    return switch (v1.dtype) {
        .bfloat16 => compareSlicesPrefixZeroInit(u16, v1.raw.hostSlice(u16).?, v2.raw.hostSlice(u16).?, v1.elems, written_elems, SENTINEL_BF16_V1, if (v2_kind == .alt) SENTINEL_BF16_V2_ALT else SENTINEL_BF16_V2, label),
        .uint32 => compareSlicesPrefixZeroInit(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_elems, SENTINEL_U32_V1, if (v2_kind == .alt) SENTINEL_U32_V2_ALT else SENTINEL_U32_V2, label),
        .int32 => compareSlicesPrefixZeroInit(i32, v1.raw.hostSlice(i32).?, v2.raw.hostSlice(i32).?, v1.elems, written_elems, SENTINEL_I32_V1, if (v2_kind == .alt) SENTINEL_I32_V2_ALT else SENTINEL_I32_V2, label),
        .float32 => compareSlicesPrefixZeroInit(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_elems, SENTINEL_F32_BITS_V1, if (v2_kind == .alt) SENTINEL_F32_BITS_V2_ALT else SENTINEL_F32_BITS_V2, label),
        .int8 => compareSlicesPrefixZeroInit(i8, v1.raw.hostSlice(i8).?, v2.raw.hostSlice(i8).?, v1.elems, written_elems, SENTINEL_I8_V1, if (v2_kind == .alt) SENTINEL_I8_V2_ALT else SENTINEL_I8_V2, label),
        .uint8 => compareSlicesPrefixZeroInit(u8, v1.raw.hostSlice(u8).?, v2.raw.hostSlice(u8).?, v1.elems, written_elems, SENTINEL_U8_V1, if (v2_kind == .alt) SENTINEL_U8_V2_ALT else SENTINEL_U8_V2, label),
        else => error.UnsupportedDType,
    };
}

fn assertMaskedZeroInitWith(
    v1: GuardedTensor,
    v2: GuardedTensor,
    written_mask: []const bool,
    v2_kind: SentinelKind,
    label: []const u8,
) !usize {
    if (v1.elems != v2.elems or v1.dtype != v2.dtype) return error.GuardedShapeMismatch;
    if (v1.is_v2 or !v2.is_v2) return error.GuardedArmMismatch;
    return switch (v1.dtype) {
        .bfloat16 => compareSlicesMaskedZeroInit(u16, v1.raw.hostSlice(u16).?, v2.raw.hostSlice(u16).?, v1.elems, written_mask, SENTINEL_BF16_V1, if (v2_kind == .alt) SENTINEL_BF16_V2_ALT else SENTINEL_BF16_V2, label),
        .uint32 => compareSlicesMaskedZeroInit(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_mask, SENTINEL_U32_V1, if (v2_kind == .alt) SENTINEL_U32_V2_ALT else SENTINEL_U32_V2, label),
        .int32 => compareSlicesMaskedZeroInit(i32, v1.raw.hostSlice(i32).?, v2.raw.hostSlice(i32).?, v1.elems, written_mask, SENTINEL_I32_V1, if (v2_kind == .alt) SENTINEL_I32_V2_ALT else SENTINEL_I32_V2, label),
        .float32 => compareSlicesMaskedZeroInit(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_mask, SENTINEL_F32_BITS_V1, if (v2_kind == .alt) SENTINEL_F32_BITS_V2_ALT else SENTINEL_F32_BITS_V2, label),
        .int8 => compareSlicesMaskedZeroInit(i8, v1.raw.hostSlice(i8).?, v2.raw.hostSlice(i8).?, v1.elems, written_mask, SENTINEL_I8_V1, if (v2_kind == .alt) SENTINEL_I8_V2_ALT else SENTINEL_I8_V2, label),
        .uint8 => compareSlicesMaskedZeroInit(u8, v1.raw.hostSlice(u8).?, v2.raw.hostSlice(u8).?, v1.elems, written_mask, SENTINEL_U8_V1, if (v2_kind == .alt) SENTINEL_U8_V2_ALT else SENTINEL_U8_V2, label),
        else => error.UnsupportedDType,
    };
}

pub fn assertGuardedEqualAndUntouched(
    a: GuardedTensor,
    b: GuardedTensor,
    label: []const u8,
) !usize {
    return assertPrefixAndUnwrittenSentinelsWith(a, b, a.elems, .primary, label);
}

fn assertPrefixAndUnwrittenSentinelsWith(
    v1: GuardedTensor,
    v2: GuardedTensor,
    written_elems: usize,
    v2_kind: SentinelKind,
    label: []const u8,
) !usize {
    if (v1.elems != v2.elems or v1.dtype != v2.dtype) return error.GuardedShapeMismatch;
    if (v1.is_v2 or !v2.is_v2) return error.GuardedArmMismatch;
    return switch (v1.dtype) {
        .bfloat16, .float16 => compareSlicesPrefixAndUnwritten(u16, v1.raw.hostSlice(u16).?, v2.raw.hostSlice(u16).?, v1.elems, written_elems, SENTINEL_BF16_V1, if (v2_kind == .alt) SENTINEL_BF16_V2_ALT else SENTINEL_BF16_V2, label),
        .uint32 => compareSlicesPrefixAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_elems, SENTINEL_U32_V1, if (v2_kind == .alt) SENTINEL_U32_V2_ALT else SENTINEL_U32_V2, label),
        .int32 => compareSlicesPrefixAndUnwritten(i32, v1.raw.hostSlice(i32).?, v2.raw.hostSlice(i32).?, v1.elems, written_elems, SENTINEL_I32_V1, if (v2_kind == .alt) SENTINEL_I32_V2_ALT else SENTINEL_I32_V2, label),
        .float32 => compareSlicesPrefixAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_elems, SENTINEL_F32_BITS_V1, if (v2_kind == .alt) SENTINEL_F32_BITS_V2_ALT else SENTINEL_F32_BITS_V2, label),
        .int8 => compareSlicesPrefixAndUnwritten(i8, v1.raw.hostSlice(i8).?, v2.raw.hostSlice(i8).?, v1.elems, written_elems, SENTINEL_I8_V1, if (v2_kind == .alt) SENTINEL_I8_V2_ALT else SENTINEL_I8_V2, label),
        .uint8 => compareSlicesPrefixAndUnwritten(u8, v1.raw.hostSlice(u8).?, v2.raw.hostSlice(u8).?, v1.elems, written_elems, SENTINEL_U8_V1, if (v2_kind == .alt) SENTINEL_U8_V2_ALT else SENTINEL_U8_V2, label),
        else => error.UnsupportedDType,
    };
}

fn assertMaskedAndUnwrittenSentinelsWith(
    v1: GuardedTensor,
    v2: GuardedTensor,
    written_mask: []const bool,
    v2_kind: SentinelKind,
    label: []const u8,
) !usize {
    if (v1.elems != v2.elems or v1.dtype != v2.dtype) return error.GuardedShapeMismatch;
    if (v1.is_v2 or !v2.is_v2) return error.GuardedArmMismatch;
    return switch (v1.dtype) {
        .bfloat16, .float16 => compareSlicesMaskedAndUnwritten(u16, v1.raw.hostSlice(u16).?, v2.raw.hostSlice(u16).?, v1.elems, written_mask, SENTINEL_BF16_V1, if (v2_kind == .alt) SENTINEL_BF16_V2_ALT else SENTINEL_BF16_V2, label),
        .uint32 => compareSlicesMaskedAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_mask, SENTINEL_U32_V1, if (v2_kind == .alt) SENTINEL_U32_V2_ALT else SENTINEL_U32_V2, label),
        .int32 => compareSlicesMaskedAndUnwritten(i32, v1.raw.hostSlice(i32).?, v2.raw.hostSlice(i32).?, v1.elems, written_mask, SENTINEL_I32_V1, if (v2_kind == .alt) SENTINEL_I32_V2_ALT else SENTINEL_I32_V2, label),
        .float32 => compareSlicesMaskedAndUnwritten(u32, v1.raw.hostSlice(u32).?, v2.raw.hostSlice(u32).?, v1.elems, written_mask, SENTINEL_F32_BITS_V1, if (v2_kind == .alt) SENTINEL_F32_BITS_V2_ALT else SENTINEL_F32_BITS_V2, label),
        .int8 => compareSlicesMaskedAndUnwritten(i8, v1.raw.hostSlice(i8).?, v2.raw.hostSlice(i8).?, v1.elems, written_mask, SENTINEL_I8_V1, if (v2_kind == .alt) SENTINEL_I8_V2_ALT else SENTINEL_I8_V2, label),
        .uint8 => compareSlicesMaskedAndUnwritten(u8, v1.raw.hostSlice(u8).?, v2.raw.hostSlice(u8).?, v1.elems, written_mask, SENTINEL_U8_V1, if (v2_kind == .alt) SENTINEL_U8_V2_ALT else SENTINEL_U8_V2, label),
        else => error.UnsupportedDType,
    };
}

// ============================================================================
// 2. Core-Math GPU Mutant Runner (Strict count == 1, Dual-Fill Control, Non-Sentinel Kills)
// ============================================================================

/// Allowed core-math / control-flow mutation site classes (final-store-only needles are excluded).
pub const MutantSiteClass = enum {
    tie_break,
    reduction,
    rounding,
    threshold,
    bounds,
    stride,
    indexing,
    quantization,
    sign_or_scale,
};

pub const MutantPatch = struct {
    name: []const u8,
    site_class: MutantSiteClass,
    needle: []const u8,
    replacement: []const u8,
};

const StrictKillReport = struct {
    strict_kills: usize = 0,
    mut_written_cells: usize = 0,
    v1_written_mut_dropped: usize = 0,
};

/// Counts ALL occurrences of `needle` in `haystack`, including overlapping matches
/// (e.g. `"1u + 1u"` in `"x + 1u + 1u + 1u"` counts as 2, not 1).
fn countOverlapping(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0 or needle.len > haystack.len) return 0;
    var hits: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |found| {
        hits += 1;
        pos = found + 1;
    }
    return hits;
}

/// Applies a single core-math mutation to `msl_source`, failing if `needle` is empty,
/// identical to `replacement`, missing (`0` hits), or ambiguous (`> 1` overlapping hits).
fn applyUniqueMutation(
    allocator: std.mem.Allocator,
    msl_source: []const u8,
    patch: MutantPatch,
) ![]u8 {
    if (patch.needle.len == 0) return error.EmptyMutantNeedle;
    if (std.mem.eql(u8, patch.needle, patch.replacement)) return error.MutantNoOpReplacement;
    const hits = countOverlapping(msl_source, patch.needle);
    if (hits == 0) {
        std.debug.print("[MUTANT {s}] FAIL: needle not found in shader source\n", .{patch.name});
        return error.MutantNeedleNotFound;
    }
    if (hits != 1) {
        std.debug.print("[MUTANT {s}] FAIL: needle matched {d} times (overlapping; must be exactly 1)\n", .{ patch.name, hits });
        return error.MutantNeedleAmbiguous;
    }
    const pos = std.mem.indexOf(u8, msl_source, patch.needle).?;
    const out = try allocator.alloc(u8, msl_source.len - patch.needle.len + patch.replacement.len);
    @memcpy(out[0..pos], msl_source[0..pos]);
    @memcpy(out[pos .. pos + patch.replacement.len], patch.replacement);
    @memcpy(out[pos + patch.replacement.len ..], msl_source[pos + patch.needle.len ..]);
    return out;
}

/// Single owner for compiling any runtime-built or mutated MSL source in tests.
/// Always content-hashes the source (`getOrCompileLangFc`) so freed heap buffers
/// whose addresses are later reused can never alias a stale cached pipeline.
pub fn compileRuntimeMslWithCache(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    msl_source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: qs.MathMode,
    fc: *const qs.FnConstants,
) !qs.Pipeline {
    return cache.getOrCompileLangFc(dev, .msl, msl_source, fn_name_z, math_mode, fc);
}

pub fn compileRuntimeMslFc(
    ctx: *qs.Context,
    msl_source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: qs.MathMode,
    fc: *const qs.FnConstants,
) !qs.Pipeline {
    return compileRuntimeMslWithCache(ctx.dev, &ctx.pipelines, msl_source, fn_name_z, math_mode, fc);
}

pub fn compileRuntimeMsl(
    ctx: *qs.Context,
    msl_source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: qs.MathMode,
) !qs.Pipeline {
    return compileRuntimeMslWithCache(ctx.dev, &ctx.pipelines, msl_source, fn_name_z, math_mode, &.none);
}

/// Single owner for patching a unique occurrence of `patch.needle` -> `patch.replacement`
/// and compiling the mutated MSL source via content-hashed `compileRuntimeMslWithCache`.
pub fn compileMutatedMslWithCache(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    fc: *const qs.FnConstants,
    patch: MutantPatch,
) !qs.Pipeline {
    const mutated = try applyUniqueMutation(allocator, msl_source, patch);
    defer allocator.free(mutated);
    return compileRuntimeMslWithCache(dev, cache, mutated, fn_name_z, math_mode, fc);
}

fn compileMutatedV2PsoWithFc(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    fc: *const qs.FnConstants,
    patch: MutantPatch,
) !qs.Pipeline {
    return compileMutatedMslWithCache(allocator, ctx.dev, &ctx.pipelines, fn_name_z, msl_source, math_mode, fc, patch);
}

/// Counts kills strictly on cells written by BOTH v1 (`va != v1_sentinel`) and the mutant
/// (`vb != v2_sentinel`) where `va != vb`, while asserting guard tails are untouched.
/// A silent no-write / failed launch leaves `vb == v2_sentinel` everywhere and yields `strict_kills == 0`.
fn countStrictKillsSlice(
    comptime T: type,
    v1_raw: []const T,
    mut_raw: []const T,
    logical_elems: usize,
    v1_sentinel: T,
    v2_sentinel: T,
) !StrictKillReport {
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, mut_raw, logical_elems, v2_sentinel);
    var rep: StrictKillReport = .{};
    for (0..logical_elems) |i| {
        const va = v1_raw[i];
        const vb = mut_raw[i];
        const v1_w = (va != v1_sentinel);
        const mut_w = (vb != v2_sentinel);
        if (mut_w) rep.mut_written_cells += 1;
        if (v1_w and mut_w and va != vb) {
            rep.strict_kills += 1;
        } else if (v1_w and !mut_w) {
            rep.v1_written_mut_dropped += 1;
        }
    }
    return rep;
}

fn countStrictNonSentinelKills(v1_out: GuardedTensor, mut_out: GuardedTensor) !StrictKillReport {
    if (v1_out.elems != mut_out.elems or v1_out.dtype != mut_out.dtype) return error.GuardedShapeMismatch;
    if (v1_out.is_v2 or !mut_out.is_v2) return error.GuardedArmMismatch;
    return switch (v1_out.dtype) {
        .bfloat16, .float16 => countStrictKillsSlice(u16, v1_out.raw.hostSlice(u16).?, mut_out.raw.hostSlice(u16).?, v1_out.elems, SENTINEL_BF16_V1, SENTINEL_BF16_V2),
        .uint32 => countStrictKillsSlice(u32, v1_out.raw.hostSlice(u32).?, mut_out.raw.hostSlice(u32).?, v1_out.elems, SENTINEL_U32_V1, SENTINEL_U32_V2),
        .int32 => countStrictKillsSlice(i32, v1_out.raw.hostSlice(i32).?, mut_out.raw.hostSlice(i32).?, v1_out.elems, SENTINEL_I32_V1, SENTINEL_I32_V2),
        .float32 => countStrictKillsSlice(u32, v1_out.raw.hostSlice(u32).?, mut_out.raw.hostSlice(u32).?, v1_out.elems, SENTINEL_F32_BITS_V1, SENTINEL_F32_BITS_V2),
        .int8 => countStrictKillsSlice(i8, v1_out.raw.hostSlice(i8).?, mut_out.raw.hostSlice(i8).?, v1_out.elems, SENTINEL_I8_V1, SENTINEL_I8_V2),
        .uint8 => countStrictKillsSlice(u8, v1_out.raw.hostSlice(u8).?, mut_out.raw.hostSlice(u8).?, v1_out.elems, SENTINEL_U8_V1, SENTINEL_U8_V2),
        else => error.UnsupportedDType,
    };
}

fn countStrictZeroInitKillsSlice(
    comptime T: type,
    v1_raw: []const T,
    mut_raw: []const T,
    logical_elems: usize,
    v1_sentinel: T,
    v2_sentinel: T,
) !StrictKillReport {
    try checkGuardTailSlice(T, v1_raw, logical_elems, v1_sentinel);
    try checkGuardTailSlice(T, mut_raw, logical_elems, v2_sentinel);
    var rep: StrictKillReport = .{};
    for (0..logical_elems) |i| {
        const va = v1_raw[i];
        const vb = mut_raw[i];
        const v1_w = (va != 0);
        const mut_w = (vb != 0);
        if (mut_w) rep.mut_written_cells += 1;
        if ((v1_w or mut_w) and va != vb) {
            rep.strict_kills += 1;
        }
        if (v1_w and !mut_w) {
            rep.v1_written_mut_dropped += 1;
        }
    }
    return rep;
}

fn countStrictZeroInitKills(v1_out: GuardedTensor, mut_out: GuardedTensor) !StrictKillReport {
    if (v1_out.elems != mut_out.elems or v1_out.dtype != mut_out.dtype) return error.GuardedShapeMismatch;
    if (v1_out.is_v2 or !mut_out.is_v2) return error.GuardedArmMismatch;
    return switch (v1_out.dtype) {
        .bfloat16 => countStrictZeroInitKillsSlice(u16, v1_out.raw.hostSlice(u16).?, mut_out.raw.hostSlice(u16).?, v1_out.elems, SENTINEL_BF16_V1, SENTINEL_BF16_V2),
        .uint32 => countStrictZeroInitKillsSlice(u32, v1_out.raw.hostSlice(u32).?, mut_out.raw.hostSlice(u32).?, v1_out.elems, SENTINEL_U32_V1, SENTINEL_U32_V2),
        .int32 => countStrictZeroInitKillsSlice(i32, v1_out.raw.hostSlice(i32).?, mut_out.raw.hostSlice(i32).?, v1_out.elems, SENTINEL_I32_V1, SENTINEL_I32_V2),
        .float32 => countStrictZeroInitKillsSlice(u32, v1_out.raw.hostSlice(u32).?, mut_out.raw.hostSlice(u32).?, v1_out.elems, SENTINEL_F32_BITS_V1, SENTINEL_F32_BITS_V2),
        .int8 => countStrictZeroInitKillsSlice(i8, v1_out.raw.hostSlice(i8).?, mut_out.raw.hostSlice(i8).?, v1_out.elems, SENTINEL_I8_V1, SENTINEL_I8_V2),
        .uint8 => countStrictZeroInitKillsSlice(u8, v1_out.raw.hostSlice(u8).?, mut_out.raw.hostSlice(u8).?, v1_out.elems, SENTINEL_U8_V1, SENTINEL_U8_V2),
        else => error.UnsupportedDType,
    };
}

pub const OutputPair = struct {
    name: []const u8,
    v1: GuardedTensor,
    v2: GuardedTensor,
    /// When set, checks `0..written_elems` bit-exact and `written_elems..elems` still at sentinels (or 0 when `zero_init_prefix`).
    /// Mutually exclusive with `written_mask`.
    written_elems: ?usize = null,
    /// When set, checks `written_mask[i] == true` bit-exact and `false` still at sentinels (or 0 when `zero_init_prefix`).
    /// Mutually exclusive with `written_elems`.
    written_mask: ?[]const bool = null,
    /// For atomic/scatter outputs whose logical prefix `0..elems` must start zero-initialized
    /// while the guard tail `elems..elems+GUARD_ELEMS` stays filled with the active sentinel.
    zero_init_prefix: bool = false,
};

fn validateOutputPair(out: OutputPair) !void {
    if (out.written_mask != null and out.written_elems != null) {
        return error.AmbiguousOutputWrittenSpec;
    }
}

fn resetAllV2OutputsWith(outputs: []const OutputPair, kind: SentinelKind) !void {
    for (outputs) |out| {
        if (out.zero_init_prefix) {
            try out.v2.resetZeroPrefixWith(kind);
        } else {
            try out.v2.resetSentinelWith(kind);
        }
    }
}

fn compareOutputPairWith(out: OutputPair, v2_kind: SentinelKind) !usize {
    if (out.zero_init_prefix) {
        return if (out.written_mask) |mask|
            try assertMaskedZeroInitWith(out.v1, out.v2, mask, v2_kind, out.name)
        else if (out.written_elems) |we|
            try assertPrefixZeroInitWith(out.v1, out.v2, we, v2_kind, out.name)
        else
            try assertPrefixZeroInitWith(out.v1, out.v2, out.v1.elems, v2_kind, out.name);
    }
    return if (out.written_mask) |mask|
        try assertMaskedAndUnwrittenSentinelsWith(out.v1, out.v2, mask, v2_kind, out.name)
    else if (out.written_elems) |we|
        try assertPrefixAndUnwrittenSentinelsWith(out.v1, out.v2, we, v2_kind, out.name)
    else
        try assertPrefixAndUnwrittenSentinelsWith(out.v1, out.v2, out.v1.elems, v2_kind, out.name);
}

fn verifyAllOutputsControlWith(outputs: []const OutputPair, v2_kind: SentinelKind, label: []const u8) !void {
    if (outputs.len == 0) return error.EmptyOutputList;
    for (outputs) |out| {
        try validateOutputPair(out);
        const mis = try compareOutputPairWith(out, v2_kind);
        if (mis != 0) {
            std.debug.print("[POSITIVE-CTRL {s}] FAIL: output '{s}' had {d} mismatches\n", .{ label, out.name, mis });
            return error.PositiveControlMismatch;
        }
    }
}

/// Public v1-vs-v2 exactness check across all outputs (written cells, unwritten logical slots,
/// and guard tails). Fails closed on ambiguous `OutputPair` specs, mismatches, unwritten-slot
/// writes, or guard-tail corruption.
pub fn verifyAllOutputsExact(outputs: []const OutputPair, label: []const u8) !void {
    try verifyAllOutputsControlWith(outputs, .primary, label);
}

pub const OutputKillReq = struct {
    output_idx: usize,
    /// Minimum strict non-sentinel kills required on this output (must be >= 1 unless
    /// `allow_zero_when_group_killed` is true for multi-output aggregate checks).
    min_kills: usize = 1,
};

pub const MutantExpectation = struct {
    patch: MutantPatch,
    /// Outputs that must be killed. Each entry's `min_kills` is enforced independently, AND
    /// the aggregate sum across all entries must be `>= min_total_kills` (must be >= 1).
    /// Duplicate `output_idx` entries or overlap with `unchanged_outputs` fail closed.
    killed_outputs: []const OutputKillReq,
    min_total_kills: usize = 1,
    /// Output indices that must remain 0-mismatch bit-exact (and guard-untouched) under this mutant.
    unchanged_outputs: []const usize = &.{},
    /// Optional post-run exact check hook (e.g. verifying exact dropped tile slot & count delta).
    extra_check: ?*const fn (outputs: []const OutputPair) anyerror!void = null,
};

fn validateMutantExpectation(outputs_len: usize, exp: MutantExpectation) !void {
    if (exp.killed_outputs.len == 0 or exp.min_total_kills == 0) return error.InvalidMutantExpectation;
    for (exp.killed_outputs, 0..) |req, i| {
        if (req.output_idx >= outputs_len) return error.InvalidMutantExpectation;
        for (exp.killed_outputs[0..i]) |prev| {
            if (prev.output_idx == req.output_idx) return error.DuplicateOutputIndex;
        }
        for (exp.unchanged_outputs) |u_idx| {
            if (u_idx == req.output_idx) return error.OverlappingOutputExpectations;
        }
    }
    for (exp.unchanged_outputs, 0..) |u_idx, i| {
        if (u_idx >= outputs_len) return error.InvalidMutantExpectation;
        for (exp.unchanged_outputs[0..i]) |prev| {
            if (prev == u_idx) return error.DuplicateOutputIndex;
        }
    }
}

fn validateMutantSuiteSpecs(outputs: []const OutputPair, cases: []const MutantExpectation) !void {
    if (outputs.len == 0) return error.EmptyOutputList;
    if (cases.len == 0) return error.EmptyMutantSuite;
    for (outputs) |out| try validateOutputPair(out);

    const num_classes = @typeInfo(MutantSiteClass).@"enum".field_names.len;
    var class_seen: [num_classes]bool = @splat(false);
    for (cases) |c| {
        const ci = @intFromEnum(c.patch.site_class);
        if (class_seen[ci]) return error.DuplicateMutantSiteClass;
        class_seen[ci] = true;
        try validateMutantExpectation(outputs.len, c);
    }
}

/// Evaluates strict non-sentinel kills on every `killed_outputs` entry independently, 0-mismatch
/// preservation on `unchanged_outputs`, untouched guard tails on EVERY output, and `extra_check`.
fn evaluateMutantOutputs(
    outputs: []const OutputPair,
    exp: MutantExpectation,
) !StrictKillReport {
    for (outputs) |out| try validateOutputPair(out);
    try validateMutantExpectation(outputs.len, exp);

    var agg: StrictKillReport = .{};
    for (exp.killed_outputs) |req| {
        const out = outputs[req.output_idx];
        const rep = if (out.zero_init_prefix)
            try countStrictZeroInitKills(out.v1, out.v2)
        else
            try countStrictNonSentinelKills(out.v1, out.v2);
        agg.strict_kills += rep.strict_kills;
        agg.mut_written_cells += rep.mut_written_cells;
        agg.v1_written_mut_dropped += rep.v1_written_mut_dropped;
        if (req.min_kills > 0 and (rep.mut_written_cells == 0 or rep.strict_kills < req.min_kills)) {
            std.debug.print(
                "[MUTANT {s} ({s})] FAIL on output '{s}': strict_kills={d} (need >= {d}), mut_written={d}, dropped={d}\n",
                .{ exp.patch.name, @tagName(exp.patch.site_class), out.name, rep.strict_kills, req.min_kills, rep.mut_written_cells, rep.v1_written_mut_dropped },
            );
            return error.MutantSurvived;
        }
    }
    for (exp.unchanged_outputs) |idx| {
        const out = outputs[idx];
        const mis = try compareOutputPairWith(out, .primary);
        if (mis != 0) {
            std.debug.print("[MUTANT {s}] FAIL: expected unchanged output '{s}' had {d} mismatches\n", .{ exp.patch.name, out.name, mis });
            return error.UnexpectedMutantSideEffect;
        }
    }
    for (outputs) |out| {
        try assertGuardTailUntouchedWith(out.v1, .primary);
        try assertGuardTailUntouchedWith(out.v2, .primary);
    }
    if (agg.mut_written_cells == 0 or agg.strict_kills < exp.min_total_kills) {
        std.debug.print(
            "[MUTANT {s} ({s})] FAIL: total strict_kills={d} (need >= {d}), mut_written={d}, dropped={d}\n",
            .{ exp.patch.name, @tagName(exp.patch.site_class), agg.strict_kills, exp.min_total_kills, agg.mut_written_cells, agg.v1_written_mut_dropped },
        );
        return error.MutantSurvived;
    }
    if (exp.extra_check) |check_fn| {
        try check_fn(outputs);
    }
    return agg;
}

/// Sole public GPU mutant runner entry.
/// Runs:
///   1. Dual-sentinel unmutated positive controls (primary V2 sentinel fill + alt V2 sentinel fill)
///      checking ALL outputs (written cells, unwritten logical slots, guard tails, and determinism).
///   2. Every core-math mutant case (enforcing unique overlapping-aware needle, unique site classes,
///      no duplicate/overlapping output indices, and strict non-sentinel kills).
pub fn runGpuMutantSuite(
    comptime UserCtx: type,
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    label: []const u8,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    outputs: []const OutputPair,
    cases: []const MutantExpectation,
    user_ctx: UserCtx,
    dispatch_fn: *const fn (*qs.Context, qs.Pipeline, UserCtx) anyerror!void,
) !void {
    return runGpuMutantSuiteWithFc(
        UserCtx,
        allocator,
        ctx,
        label,
        fn_name_z,
        msl_source,
        math_mode,
        &.none,
        outputs,
        cases,
        user_ctx,
        dispatch_fn,
    );
}

pub fn runGpuMutantSuiteWithFc(
    comptime UserCtx: type,
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    label: []const u8,
    fn_name_z: [:0]const u8,
    msl_source: []const u8,
    math_mode: qs.MathMode,
    fc: *const qs.FnConstants,
    outputs: []const OutputPair,
    cases: []const MutantExpectation,
    user_ctx: UserCtx,
    dispatch_fn: *const fn (*qs.Context, qs.Pipeline, UserCtx) anyerror!void,
) !void {
    try validateMutantSuiteSpecs(outputs, cases);

    // 1. Mandatory dual-fill all-output positive controls with the unmutated v2 PSO
    //    (proves both sentinel independence and deterministic repeated execution).
    //    Content-hash `msl_source` via the single runtime-compile owner because callers may pass heap slices.
    const ctrl_pso = try compileRuntimeMslFc(ctx, msl_source, fn_name_z, math_mode, fc);
    for ([_]SentinelKind{ .primary, .alt }) |skind| {
        try resetAllV2OutputsWith(outputs, skind);
        try dispatch_fn(ctx, ctrl_pso, user_ctx);
        try verifyAllOutputsControlWith(outputs, skind, label);
    }

    // 2. Compiled core-math GPU mutants (unique needle, strict non-sentinel kills).
    for (cases) |c| {
        const mut_pso = try compileMutatedV2PsoWithFc(allocator, ctx, fn_name_z, msl_source, math_mode, fc, c.patch);
        try resetAllV2OutputsWith(outputs, .primary);
        try dispatch_fn(ctx, mut_pso, user_ctx);
        _ = try evaluateMutantOutputs(outputs, c);
    }
}

// ============================================================================
// 3. Branch-Coverage Tracker & Shared Input Generators / Buffer Auditors
// ============================================================================

pub fn BranchTracker(comptime E: type) type {
    const field_names = @typeInfo(E).@"enum".field_names;
    return struct {
        const Self = @This();
        pub const NUM_BRANCHES: usize = field_names.len;
        counts: [NUM_BRANCHES]usize = @splat(0),

        pub fn record(self: *Self, b: E) void {
            self.counts[@intFromEnum(b)] += 1;
        }

        pub fn recordN(self: *Self, b: E, n: usize) void {
            self.counts[@intFromEnum(b)] += n;
        }

        pub fn get(self: *const Self, b: E) usize {
            return self.counts[@intFromEnum(b)];
        }

        pub fn merge(self: *Self, other: Self) void {
            for (&self.counts, other.counts) |*dst, src| dst.* += src;
        }

        pub fn assertAllReached(self: *const Self, label: []const u8) !void {
            var missing: usize = 0;
            inline for (field_names, 0..) |fname, i| {
                if (self.counts[i] == 0) {
                    std.debug.print("[GATE-BRANCH] FAIL ({s}): branch '{s}' reached 0 times\n", .{ label, fname });
                    missing += 1;
                }
            }
            if (missing > 0) return error.UncoveredGateBranch;
        }

        pub fn assertRequiredReached(self: *const Self, label: []const u8, required: []const E) !void {
            var missing: usize = 0;
            for (required) |b| {
                if (self.get(b) == 0) {
                    std.debug.print("[GATE-BRANCH] FAIL ({s}): required branch '{s}' reached 0 times\n", .{ label, @tagName(b) });
                    missing += 1;
                }
            }
            if (missing > 0) return error.UncoveredGateBranch;
        }
    };
}

pub const RouterLogitBranch = enum {
    normal_spread,
    exact_tie_top_k,
    extreme_negative_tie,
    neg_inf_clamp_tail,
    all_nan_clamp,
    boundary_expert_zero,
    boundary_expert_last,
};

pub const RouterFillMode = enum {
    recorded_with_ties,
    adversarial_all_edges,
};

/// Audits one decoded f32 router logit row using exact highest-index-wins top-K selection so
/// `boundary_expert_zero`/`boundary_expert_last` fire ONLY when expert 0 or NE-1 actually wins
/// a finite rank `< nk`, and `exact_tie_top_k` fires ONLY on a non-uniform row with >= 4 tied maxes.
fn auditRouterRowF32(
    row: []const f32,
    nk: usize,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    const ne = row.len;
    std.debug.assert(ne <= 256 and ne >= nk and nk >= 1);
    var nan_cnt: usize = 0;
    var neg_inf_cnt: usize = 0;
    var fin_cnt: usize = 0;
    var max_v: f32 = -std.math.inf(f32);
    var min_v: f32 = std.math.inf(f32);
    for (row) |v| {
        if (std.math.isNan(v)) {
            nan_cnt += 1;
        } else if (std.math.isNegativeInf(v)) {
            neg_inf_cnt += 1;
        } else {
            fin_cnt += 1;
            if (v > max_v) max_v = v;
            if (v < min_v) min_v = v;
        }
    }
    if (nan_cnt == ne) {
        tracker.record(.all_nan_clamp);
        return;
    }
    if (neg_inf_cnt > 0 and fin_cnt < nk) {
        tracker.record(.neg_inf_clamp_tail);
    }
    const is_extreme_neg_tie = (fin_cnt == ne and max_v == min_v and max_v <= -40.0);
    if (is_extreme_neg_tie) {
        tracker.record(.extreme_negative_tie);
    }
    const is_spread = (fin_cnt == ne and max_v > min_v + 1.0);
    if (is_spread) {
        tracker.record(.normal_spread);
    }

    if (fin_cnt > 0) {
        // Non-uniform row with >= 4 experts tied at max_v -> genuine top-K tie-break exercise.
        if (!is_extreme_neg_tie and max_v > min_v + 1.0) {
            var tie_at_max: usize = 0;
            for (row) |v| {
                if (!std.math.isNan(v) and v == max_v) tie_at_max += 1;
            }
            if (tie_at_max >= 4) tracker.record(.exact_tie_top_k);
        }

        // Exact highest-index-wins top-K selection (rank < nk) for finite candidates.
        var used: [256]bool = @splat(false);
        for (0..nk) |_| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: ?usize = null;
            for (row, 0..) |v, e| {
                if (used[e] or std.math.isNan(v) or std.math.isNegativeInf(v)) continue;
                if (best_i == null or v >= best_v) {
                    best_v = v;
                    best_i = e;
                }
            }
            if (best_i) |winner| {
                used[winner] = true;
                if (winner == 0) tracker.record(.boundary_expert_zero);
                if (winner == ne - 1) tracker.record(.boundary_expert_last);
            }
        }
    }
}

/// Audits a `bf16` router logits buffer (`[m_rows, ne]`) and records ONLY branches genuinely
/// present in the buffer into `tracker`.
pub fn auditRouterLogitsBf16(
    logits: []const u16,
    m_rows: usize,
    ne: usize,
    nk: usize,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(logits.len >= m_rows * ne and ne <= 256 and ne >= nk and nk >= 1);
    var row_f32: [256]f32 = undefined;
    for (0..m_rows) |r| {
        const row = logits[r * ne .. (r + 1) * ne];
        for (row, 0..) |bits, e| row_f32[e] = bf16BitsToF32(bits);
        auditRouterRowF32(row_f32[0..ne], nk, tracker);
    }
}

/// Audits an `f32` router logits buffer (`[m_rows, ne]`) and records ONLY branches genuinely
/// present in the buffer into `tracker`.
pub fn auditRouterLogitsF32(
    logits: []const f32,
    m_rows: usize,
    ne: usize,
    nk: usize,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(logits.len >= m_rows * ne and ne <= 256 and ne >= nk and nk >= 1);
    for (0..m_rows) |r| {
        auditRouterRowF32(logits[r * ne .. (r + 1) * ne], nk, tracker);
    }
}

/// Fills `[m_rows, ne]` bf16 router logits and updates `tracker` by auditing the resulting buffer.
pub fn fillRouterLogitsBf16(
    dst: []u16,
    m_rows: usize,
    ne: usize,
    nk: usize,
    seed: u64,
    mode: RouterFillMode,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(dst.len >= m_rows * ne and ne >= 64 and ne <= 256 and nk >= 1);
    fillDeterministicBf16(dst[0 .. m_rows * ne], seed, 4.0);
    const tie_val = f32ToBf16Bits(9.5);
    const sub_val = f32ToBf16Bits(4.25);
    switch (mode) {
        .recorded_with_ties => {
            // Row 0: 4-way exact tie at 9.5 (> background max 4.0) across distinct lanes including
            // expert 0 and expert NE-1 (both rank < 4 < NK), plus 4 sub-dominant experts at 4.25
            // so per-step bf16 rounding diverges from f32 sum even at M = 1.
            dst[0] = tie_val;
            dst[17] = tie_val;
            dst[49] = tie_val;
            dst[ne - 1] = tie_val;
            dst[3] = sub_val;
            dst[21] = sub_val;
            dst[88 % ne] = sub_val;
            dst[140 % ne] = sub_val;
        },
        .adversarial_all_edges => {
            // Row 0: all-equal -50.0 (extreme negative, 256-way tie -> highest IDs NE-1..NE-NK).
            @memset(dst[0..ne], f32ToBf16Bits(-50.0));
            // Row 1: (NE - 6) experts at -inf + 6 finite experts -> tail slots clamp to NE-1.
            if (m_rows >= 2) {
                const neg_inf_bf16: u16 = 0xFF80;
                @memset(dst[ne .. 2 * ne], neg_inf_bf16);
                dst[ne + 5] = f32ToBf16Bits(1.0);
                dst[ne + 40] = f32ToBf16Bits(2.0);
                dst[ne + 100 % ne] = f32ToBf16Bits(3.0);
                dst[ne + 150 % ne] = f32ToBf16Bits(4.0);
                dst[ne + 200 % ne] = f32ToBf16Bits(5.0);
                dst[ne + (ne - 2)] = f32ToBf16Bits(6.0);
            }
            // Row 2: all NaN (0x7FC0) -> every slot clamps to NE-1.
            if (m_rows >= 3) {
                const qnan_bf16: u16 = 0x7FC0;
                @memset(dst[2 * ne .. 3 * ne], qnan_bf16);
            }
            // Row 3: 4-way exact tie at 9.5 strictly above background max 4.0 (experts 0, 17, 49, NE-1
            // all land in rank 0..3 < NK) plus sub-dominant 4.25.
            if (m_rows >= 4) {
                dst[3 * ne + 0] = tie_val;
                dst[3 * ne + 17] = tie_val;
                dst[3 * ne + 49] = tie_val;
                dst[3 * ne + (ne - 1)] = tie_val;
                dst[3 * ne + 3] = sub_val;
                dst[3 * ne + 21] = sub_val;
                dst[3 * ne + 88 % ne] = sub_val;
                dst[3 * ne + 140 % ne] = sub_val;
            }
        },
    }
    auditRouterLogitsBf16(dst, m_rows, ne, nk, tracker);
}

/// Fills `[m_rows, ne]` f32 router logits and updates `tracker` by auditing the resulting buffer.
pub fn fillRouterLogitsF32(
    dst: []f32,
    m_rows: usize,
    ne: usize,
    nk: usize,
    seed: u64,
    mode: RouterFillMode,
    tracker: *BranchTracker(RouterLogitBranch),
) void {
    std.debug.assert(dst.len >= m_rows * ne and ne >= 64 and ne <= 256 and nk >= 1);
    fillDeterministicF32(dst[0 .. m_rows * ne], seed, 4.0);
    switch (mode) {
        .recorded_with_ties => {
            dst[0] = 9.5;
            dst[17] = 9.5;
            dst[49] = 9.5;
            dst[ne - 1] = 9.5;
            dst[3] = 4.25;
            dst[21] = 4.25;
            dst[88 % ne] = 4.25;
            dst[140 % ne] = 4.25;
        },
        .adversarial_all_edges => {
            @memset(dst[0..ne], -50.0);
            if (m_rows >= 2) {
                @memset(dst[ne .. 2 * ne], -std.math.inf(f32));
                dst[ne + 5] = 1.0;
                dst[ne + 40] = 2.0;
                dst[ne + 100 % ne] = 3.0;
                dst[ne + 150 % ne] = 4.0;
                dst[ne + 200 % ne] = 5.0;
                dst[ne + (ne - 2)] = 6.0;
            }
            if (m_rows >= 3) {
                @memset(dst[2 * ne .. 3 * ne], std.math.nan(f32));
            }
            if (m_rows >= 4) {
                dst[3 * ne + 0] = 9.5;
                dst[3 * ne + 17] = 9.5;
                dst[3 * ne + 49] = 9.5;
                dst[3 * ne + (ne - 1)] = 9.5;
                dst[3 * ne + 3] = 4.25;
                dst[3 * ne + 21] = 4.25;
                dst[3 * ne + 88 % ne] = 4.25;
                dst[3 * ne + 140 % ne] = 4.25;
            }
        },
    }
    auditRouterLogitsF32(dst, m_rows, ne, nk, tracker);
}

pub const RouteIndsBranch = enum {
    expert_zero_active,
    expert_last_active,
    expert_last_hot,
    all_experts_active,
    hot_exact_thresh,
    cold_exact_thresh_m1,
    count_tie_planted_pair,
    hot_exact_tile_multiple,
    hot_partial_multi_tile,
    hot_three_plus_tiles,
    oob_small_p,
    oob_large_p,
};

pub const RouteIndsConfig = struct {
    e_cnt: u32 = 256,
    hot_thresh: u32 = 4,
    tile_bm: u32 = 64,
    seed: u64 = 0,
};

fn isReservedExpert(cand: u32, reserved: []const u32) bool {
    for (reserved) |r| {
        if (cand == r) return true;
    }
    return false;
}

fn nextUnreservedExpert(raw: u32, e_cnt: u32, reserved: []const u32) u32 {
    var cand = raw % e_cnt;
    var steps: u32 = 0;
    while (isReservedExpert(cand, reserved) and steps < e_cnt) : (steps += 1) {
        cand = (cand + 1) % e_cnt;
    }
    return cand;
}

/// Audits a `u32` routing expert-index buffer against `cfg` and records ONLY branches genuinely
/// present in the buffer into `tracker`:
/// - All hot-tile branches strictly require `c >= cfg.hot_thresh` (cold experts never count).
/// - `cold_exact_thresh_m1` strictly requires active `c > 0 and c == cfg.hot_thresh - 1`.
/// - `count_tie_planted_pair` checks the planted pair (`PLANTED_EXP_TIE_A`, `PLANTED_EXP_TIE_B`)
///   specifically (never satisfied by accidental random collisions).
pub fn auditRouteInds(
    inds: []const u32,
    cfg: RouteIndsConfig,
    tracker: *BranchTracker(RouteIndsBranch),
) void {
    std.debug.assert(cfg.e_cnt >= 32 and cfg.e_cnt <= 256 and cfg.tile_bm >= 1 and cfg.hot_thresh >= 1);
    var hist: [256]u32 = @splat(0);
    var oob_cnt: usize = 0;
    for (inds) |ex| {
        if (ex < cfg.e_cnt) {
            hist[ex] += 1;
        } else {
            oob_cnt += 1;
        }
    }
    if (hist[0] > 0) tracker.record(.expert_zero_active);
    if (hist[cfg.e_cnt - 1] > 0) tracker.record(.expert_last_active);
    if (hist[cfg.e_cnt - 1] >= cfg.hot_thresh) tracker.record(.expert_last_hot);

    var active: u32 = 0;
    var has_hot_exact = false;
    var has_cold_m1 = false;
    var has_hot_exact_mult = false;
    var has_hot_partial_multi = false;
    var has_hot_three_plus = false;
    for (0..cfg.e_cnt) |e| {
        const c = hist[e];
        if (c > 0) active += 1;
        if (c == cfg.hot_thresh) has_hot_exact = true;
        if (cfg.hot_thresh >= 2 and c > 0 and c == cfg.hot_thresh - 1) has_cold_m1 = true;
        if (c >= cfg.hot_thresh) {
            const n_tiles = (c + cfg.tile_bm - 1) / cfg.tile_bm;
            if ((c % cfg.tile_bm) == 0) has_hot_exact_mult = true;
            if (n_tiles >= 2 and (c % cfg.tile_bm) != 0) has_hot_partial_multi = true;
            if (n_tiles >= 3) has_hot_three_plus = true;
        }
    }
    if (active == cfg.e_cnt) tracker.record(.all_experts_active);
    if (has_hot_exact) tracker.record(.hot_exact_thresh);
    if (has_cold_m1) tracker.record(.cold_exact_thresh_m1);
    if (has_hot_exact_mult) tracker.record(.hot_exact_tile_multiple);
    if (has_hot_partial_multi) tracker.record(.hot_partial_multi_tile);
    if (has_hot_three_plus) tracker.record(.hot_three_plus_tiles);

    if (hist[PLANTED_EXP_TIE_A] >= 2 and hist[PLANTED_EXP_TIE_A] == hist[PLANTED_EXP_TIE_B]) {
        tracker.record(.count_tie_planted_pair);
    }

    if (oob_cnt > 0) {
        if (inds.len < cfg.e_cnt) {
            tracker.record(.oob_small_p);
        } else {
            tracker.record(.oob_large_p);
        }
    }
}

/// Fills a `u32` routing expert-index buffer across the full `0..e_cnt-1` range (never truncating
/// with `r % 251`), keeping planted boundary experts (`hot_thresh`, `hot_thresh - 1`, planted tie
/// pair `20`/`25`, hot exact-multiple / partial-multi / 3+-tile experts, expert `0` and `e_cnt - 1`,
/// and OOB IDs) strictly undiluted by the background fill, then audits the resulting buffer into
/// `tracker`.
pub fn fillRouteInds(
    dst: []u32,
    cfg: RouteIndsConfig,
    tracker: *BranchTracker(RouteIndsBranch),
) void {
    const p = dst.len;
    const e_cnt = cfg.e_cnt;
    const last_e = e_cnt - 1;
    std.debug.assert(e_cnt >= 32 and e_cnt <= 256 and cfg.tile_bm >= 1 and cfg.hot_thresh >= 1 and p >= 1);

    if (p == 1) {
        dst[0] = last_e;
        auditRouteInds(dst, cfg, tracker);
        return;
    }
    if (p == 2) {
        dst[0] = last_e;
        dst[1] = e_cnt;
        auditRouteInds(dst, cfg, tracker);
        return;
    }

    // Target counts for hot-tile experts, guaranteed >= cfg.hot_thresh for ANY (hot_thresh, tile_bm).
    const full_tile_c: u32 = ((@max(cfg.hot_thresh, cfg.tile_bm) + cfg.tile_bm - 1) / cfg.tile_bm) * cfg.tile_bm;
    const partial_multi_c: u32 = @max(full_tile_c, cfg.tile_bm) + 1; // >= hot_thresh, >= 2 tiles, partial tail
    const three_tile_c: u32 = @max(2 * cfg.tile_bm + 7, full_tile_c + cfg.tile_bm + 7); // >= hot_thresh, >= 3 tiles

    const reserved = [_]u32{
        PLANTED_EXP_PARTIAL_MULTI,
        PLANTED_EXP_FULL_TILE,
        PLANTED_EXP_HOT_EXACT,
        PLANTED_EXP_COLD_M1,
        PLANTED_EXP_TIE_A,
        PLANTED_EXP_TIE_B,
        last_e,
    };

    const min_for_full_large: usize = @as(usize, e_cnt) +
        @as(usize, cfg.hot_thresh) + @as(usize, cfg.hot_thresh - 1) +
        @as(usize, full_tile_c) + @as(usize, partial_multi_c) + @as(usize, three_tile_c) + 16;

    if (p >= min_for_full_large) {
        // Large P: EVERY expert 0..E-1 active, PLUS exact undiluted hot_thresh, hot_thresh-1,
        // hot exact-tile-multiple, hot partial-multi-tile, hot 3+-tile (on expert E-1), planted
        // count tie (20 & 25), and 2 OOB IDs.
        for (0..e_cnt) |e| dst[e] = @intCast(e);
        var pos: usize = e_cnt;

        for (0..three_tile_c - 1) |_| {
            dst[pos] = last_e;
            pos += 1;
        }
        for (0..full_tile_c - 1) |_| {
            dst[pos] = PLANTED_EXP_FULL_TILE;
            pos += 1;
        }
        for (0..partial_multi_c - 1) |_| {
            dst[pos] = PLANTED_EXP_PARTIAL_MULTI;
            pos += 1;
        }
        for (0..cfg.hot_thresh - 1) |_| {
            dst[pos] = PLANTED_EXP_HOT_EXACT;
            pos += 1;
        }
        if (cfg.hot_thresh >= 2) {
            for (0..cfg.hot_thresh - 2) |_| {
                dst[pos] = PLANTED_EXP_COLD_M1;
                pos += 1;
            }
        }
        // Planted count tie: experts 20 and 25 both get count = 6 (add 5 each).
        for (0..5) |_| {
            dst[pos] = PLANTED_EXP_TIE_B;
            pos += 1;
        }
        for (0..5) |_| {
            dst[pos] = PLANTED_EXP_TIE_A;
            pos += 1;
        }
        while (pos + 2 < p) : (pos += 1) {
            const raw: u32 = @truncate(splitmix64(cfg.seed ^ (@as(u64, p) * 131 +% @as(u64, pos))));
            dst[pos] = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        dst[p - 2] = 9999;
        dst[p - 1] = e_cnt;
    } else if (p >= 512) {
        // Medium-large P (512..min_for_full_large-1): all E experts active + hot boundary + OOB IDs.
        for (0..e_cnt) |e| dst[e] = @intCast(e);
        var pos: usize = e_cnt;
        const add_e_last: usize = @min(@as(usize, full_tile_c - 1), (p - 2 - pos) / 3);
        for (0..add_e_last) |_| {
            dst[pos] = last_e;
            pos += 1;
        }
        if (pos + full_tile_c - 1 + 2 <= p) {
            for (0..full_tile_c - 1) |_| {
                dst[pos] = PLANTED_EXP_FULL_TILE;
                pos += 1;
            }
        }
        if (pos + partial_multi_c - 1 + 2 <= p) {
            for (0..partial_multi_c - 1) |_| {
                dst[pos] = PLANTED_EXP_PARTIAL_MULTI;
                pos += 1;
            }
        }
        if (pos + cfg.hot_thresh - 1 + 2 <= p) {
            for (0..cfg.hot_thresh - 1) |_| {
                dst[pos] = PLANTED_EXP_HOT_EXACT;
                pos += 1;
            }
        }
        if (cfg.hot_thresh >= 2 and pos + cfg.hot_thresh - 2 + 2 <= p) {
            for (0..cfg.hot_thresh - 2) |_| {
                dst[pos] = PLANTED_EXP_COLD_M1;
                pos += 1;
            }
        }
        if (pos + 10 + 2 <= p) {
            for (0..5) |_| {
                dst[pos] = PLANTED_EXP_TIE_B;
                pos += 1;
            }
            for (0..5) |_| {
                dst[pos] = PLANTED_EXP_TIE_A;
                pos += 1;
            }
        }
        while (pos + 2 < p) : (pos += 1) {
            const raw: u32 = @truncate(splitmix64(cfg.seed ^ (@as(u64, p) * 131 +% @as(u64, pos))));
            dst[pos] = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        dst[p - 2] = 9999;
        dst[p - 1] = e_cnt;
    } else if (p >= 256) {
        // Recorded P=256..511: exact planted boundary experts so every mutant is deterministically killed!
        // Background fills unreserved experts capped strictly below `hot_thresh` so `PLANTED_EXP_HOT_EXACT`
        // (expert 11, c == hot_thresh) is deterministically the sole smallest hot expert.
        var pos: usize = 0;
        const e_last_c: usize = @min(@as(usize, partial_multi_c), p / 3);
        for (0..e_last_c) |_| {
            dst[pos] = last_e;
            pos += 1;
        }
        if (pos + cfg.hot_thresh + 2 <= p) {
            for (0..cfg.hot_thresh) |_| {
                dst[pos] = PLANTED_EXP_HOT_EXACT;
                pos += 1;
            }
        }
        if (cfg.hot_thresh >= 2 and pos + cfg.hot_thresh - 1 + 2 <= p) {
            for (0..cfg.hot_thresh - 1) |_| {
                dst[pos] = PLANTED_EXP_COLD_M1;
                pos += 1;
            }
        }
        if (pos + 12 + 2 <= p) {
            for (0..6) |_| {
                dst[pos] = PLANTED_EXP_TIE_B;
                pos += 1;
            }
            for (0..6) |_| {
                dst[pos] = PLANTED_EXP_TIE_A;
                pos += 1;
            }
        }
        if (pos + 1 + 2 <= p) {
            dst[pos] = PLANTED_EXP_PARTIAL_MULTI;
            pos += 1;
        }
        var bg_hist: [256]u32 = @splat(0);
        const bg_cap: u32 = if (cfg.hot_thresh >= 2) cfg.hot_thresh - 1 else 1;
        while (pos + 2 < p) : (pos += 1) {
            const raw: u32 = @truncate(splitmix64(cfg.seed ^ (@as(u64, p) * 97 +% @as(u64, pos))));
            var cand = nextUnreservedExpert(raw, e_cnt, &reserved);
            var tries: u32 = 0;
            while ((isReservedExpert(cand, &reserved) or bg_hist[cand] >= bg_cap) and tries < e_cnt) : (tries += 1) {
                cand = (cand + 1) % e_cnt;
            }
            bg_hist[cand] += 1;
            dst[pos] = cand;
        }
        dst[p - 2] = 9999;
        dst[p - 1] = e_cnt;
    } else {
        // Small P (< 256): full 0..E-1 range, expert 0 and E-1 active, hot/cold threshold when
        // P fits, planted count tie (20 & 25), and 2 OOB IDs.
        for (dst, 0..) |*slot, i| {
            const raw: u32 = @truncate(splitmix64(cfg.seed ^ (@as(u64, p) * 101 +% @as(u64, i))));
            slot.* = nextUnreservedExpert(raw, e_cnt, &reserved);
        }
        if (p >= 20) {
            var pos: usize = 0;
            const hot_c: usize = @min(@as(usize, cfg.hot_thresh + 1), p / 4);
            for (0..hot_c) |_| {
                dst[pos] = last_e;
                pos += 1;
            }
            if (pos + cfg.hot_thresh + 2 <= p) {
                for (0..cfg.hot_thresh) |_| {
                    dst[pos] = PLANTED_EXP_HOT_EXACT;
                    pos += 1;
                }
            }
            if (cfg.hot_thresh >= 2 and pos + cfg.hot_thresh - 1 + 2 <= p) {
                for (0..cfg.hot_thresh - 1) |_| {
                    dst[pos] = PLANTED_EXP_COLD_M1;
                    pos += 1;
                }
            }
            if (pos + 5 + 2 <= p) {
                dst[pos] = PLANTED_EXP_TIE_B;
                dst[pos + 1] = PLANTED_EXP_TIE_B;
                dst[pos + 2] = PLANTED_EXP_TIE_A;
                dst[pos + 3] = PLANTED_EXP_TIE_A;
                dst[pos + 4] = PLANTED_EXP_PARTIAL_MULTI;
            }
            dst[p - 2] = 9999;
            dst[p - 1] = e_cnt;
        } else {
            // 3 <= p < 20: still plant expert 0, expert E-1, and an OOB ID.
            dst[0] = 0;
            dst[1] = last_e;
            dst[p - 1] = e_cnt;
        }
    }

    auditRouteInds(dst, cfg, tracker);
}

// ============================================================================
// 4. Host Unit Tests (Negative & Positive Proofs for Every Failure Mode)
// ============================================================================

fn makeHostGuardedU32(buf: []u32, logical_elems: usize, is_v2: bool) GuardedTensor {
    const raw = qs.Tensor.initContiguous(null, 0, @ptrCast(buf.ptr), &.{@intCast(buf.len)}, .uint32) catch unreachable;
    const view = qs.Tensor.initContiguous(null, 0, @ptrCast(buf.ptr), &.{@intCast(logical_elems)}, .uint32) catch unreachable;
    return .{
        .raw = raw,
        .view = view,
        .elems = logical_elems,
        .dtype = .uint32,
        .is_v2 = is_v2,
    };
}

test "harness: applyUniqueMutation enforces overlapping count == 1 and rejects empty or no-op patches" {
    const allocator = std.testing.allocator;
    const src = "const uint a = x + 1u + 1u + 1u;\nconst uint c = z * 2u;\n";

    // Unique match succeeds cleanly.
    const ok = try applyUniqueMutation(allocator, src, .{
        .name = "unique_mul",
        .site_class = .stride,
        .needle = "z * 2u",
        .replacement = "z * 4u",
    });
    defer allocator.free(ok);
    try std.testing.expect(std.mem.indexOf(u8, ok, "z * 4u") != null);
    try std.testing.expect(std.mem.indexOf(u8, ok, "z * 2u") == null);

    // 0 hits fails with MutantNeedleNotFound.
    try std.testing.expectError(error.MutantNeedleNotFound, applyUniqueMutation(allocator, src, .{
        .name = "missing",
        .site_class = .bounds,
        .needle = "does_not_exist",
        .replacement = "x",
    }));

    // 2 disjoint hits fails with MutantNeedleAmbiguous.
    try std.testing.expectError(error.MutantNeedleAmbiguous, applyUniqueMutation(allocator, src, .{
        .name = "two_hits",
        .site_class = .indexing,
        .needle = "const uint ",
        .replacement = "uint ",
    }));

    // Overlapping needle hits (`"1u + 1u"` occurs twice overlapping in `"1u + 1u + 1u"`) MUST fail!
    try std.testing.expectEqual(@as(usize, 2), countOverlapping("x + 1u + 1u + 1u", "1u + 1u"));
    try std.testing.expectError(error.MutantNeedleAmbiguous, applyUniqueMutation(allocator, src, .{
        .name = "overlapping",
        .site_class = .reduction,
        .needle = "1u + 1u",
        .replacement = "2u + 2u",
    }));

    // Empty needle fails.
    try std.testing.expectError(error.EmptyMutantNeedle, applyUniqueMutation(allocator, src, .{
        .name = "empty",
        .site_class = .rounding,
        .needle = "",
        .replacement = "x",
    }));

    // Identical replacement fails.
    try std.testing.expectError(error.MutantNoOpReplacement, applyUniqueMutation(allocator, src, .{
        .name = "noop",
        .site_class = .tie_break,
        .needle = "z * 2u",
        .replacement = "z * 2u",
    }));
}

test "harness: compileMutatedV2PsoWithFc and runGpuMutantSuiteWithFc content-hash heap sources across reused addresses" {
    // Regression test for address-based `getOrCompileStaticFc` aliasing on freed heap buffers:
    // two equal-length mutants allocated at the exact same address MUST compile distinct PSOs,
    // and two distinct heap-allocated control sources at the same address MUST also compile
    // distinct PSOs (both with `fc == .none` and with non-empty `FnConstants`).
    const StubCompile = struct {
        var next_id: usize = 0;

        fn makeKernel() qs.backend.CompiledKernel {
            next_id += 1;
            return .{
                .raw = @ptrFromInt(0x10000 + next_id * 16),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = 0,
            };
        }

        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return makeKernel();
        }

        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return makeKernel();
        }
    };
    StubCompile.next_id = 0;

    var vt = qs.backend.stubVTable(.metal);
    vt.kernelCompile = StubCompile.compile;
    vt.kernelCompileFc = StubCompile.compileFc;

    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .os, .macos, .host);
    try prof.setField(std.testing.allocator, .unified_memory, true, .host);
    try prof.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 1 << 30, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var ctx = try qs.Context.initForTest(std.testing.allocator, &vt, facts);
    defer ctx.deinit();

    // FixedBufferAllocator rewinds end_index to 0 on free of the top allocation, deterministically
    // handing consecutive same-length mutant buffers the exact same base address.
    var slot_buf: [512]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&slot_buf);
    const reusing_alloc = fba.allocator();

    // Sanity check that `reusing_alloc` truly reuses the exact same address.
    const probe1 = try reusing_alloc.alloc(u8, 64);
    const probe1_addr = @intFromPtr(probe1.ptr);
    reusing_alloc.free(probe1);
    const probe2 = try reusing_alloc.alloc(u8, 64);
    const probe2_addr = @intFromPtr(probe2.ptr);
    reusing_alloc.free(probe2);
    try std.testing.expectEqual(probe1_addr, probe2_addr);

    const base_src = "kernel void k(device uint* y [[buffer(0)]]) { y[0] = 1u + 2u; }";
    const patch_a: MutantPatch = .{
        .name = "mut_a",
        .site_class = .rounding,
        .needle = "1u + 2u",
        .replacement = "1u - 2u",
    };
    const patch_b: MutantPatch = .{
        .name = "mut_b",
        .site_class = .indexing,
        .needle = "1u + 2u",
        .replacement = "1u * 2u",
    };

    // 1. Direct `compileMutatedV2PsoWithFc` (both `fc = .none` and specialized `fc`).
    var fc_spec: qs.FnConstants = .none;
    try fc_spec.putUint32(0, 16);
    for ([_]*const qs.FnConstants{ &.none, &fc_spec }) |fc| {
        const pso_a = try compileMutatedV2PsoWithFc(reusing_alloc, &ctx, "k", base_src, .mlx_safe, fc, patch_a);
        const pso_b = try compileMutatedV2PsoWithFc(reusing_alloc, &ctx, "k", base_src, .mlx_safe, fc, patch_b);
        try std.testing.expect(pso_a.raw != pso_b.raw);
    }

    // 2. Full `runGpuMutantSuiteWithFc`: heap-allocated control source + two equal-length mutants
    //    on `reusing_alloc`. Each mutant must receive a distinct PSO from control and from the
    //    previous mutant, and a second heap control source of the same length at the same address
    //    must also compile a distinct control PSO.
    const Rec = struct {
        psos: [8]?*anyopaque = @splat(null),
        count: usize = 0,
        v2_buf: *[6]u32,
        ctrl_raw: ?*anyopaque = null,
    };
    const Dispatch = struct {
        fn run(_: *qs.Context, pso: qs.Pipeline, rec: *Rec) anyerror!void {
            rec.psos[rec.count] = pso.raw;
            rec.count += 1;
            const is_ctrl = if (rec.ctrl_raw) |cr| cr == pso.raw else blk: {
                rec.ctrl_raw = pso.raw;
                break :blk true;
            };
            const val: u32 = if (is_ctrl) 10 else @intCast(100 + rec.count);
            rec.v2_buf[0] = val;
            rec.v2_buf[1] = val + 1;
            rec.v2_buf[2] = val + 2;
            rec.v2_buf[3] = val + 3;
        }
    };

    var v1_buf = [_]u32{ 10, 11, 12, 13, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var v2_buf = [_]u32{ 0, 0, 0, 0, SENTINEL_U32_V2, SENTINEL_U32_V2 };
    const outs = [_]OutputPair{.{
        .name = "y",
        .v1 = makeHostGuardedU32(&v1_buf, 4, false),
        .v2 = makeHostGuardedU32(&v2_buf, 4, true),
    }};
    const cases = [_]MutantExpectation{
        .{ .patch = patch_a, .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }} },
        .{ .patch = patch_b, .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }} },
    };

    // Separate FixedBufferAllocator for the heap control sources so we reuse their address too.
    var ctrl_slot: [256]u8 = undefined;
    var ctrl_fba = std.heap.FixedBufferAllocator.init(&ctrl_slot);
    const ctrl_alloc = ctrl_fba.allocator();

    const ctrl_src_1 = try ctrl_alloc.dupe(u8, base_src);
    const ctrl_src_1_addr = @intFromPtr(ctrl_src_1.ptr);
    var rec1: Rec = .{ .v2_buf = &v2_buf };
    try runGpuMutantSuiteWithFc(*Rec, reusing_alloc, &ctx, "reuse_ctrl_1", "k", ctrl_src_1, .mlx_safe, &fc_spec, &outs, &cases, &rec1, Dispatch.run);
    ctrl_alloc.free(ctrl_src_1);
    // 2 control runs (primary + alt sentinel) + 2 mutant runs = 4 dispatches.
    try std.testing.expectEqual(@as(usize, 4), rec1.count);
    try std.testing.expectEqual(rec1.psos[0].?, rec1.psos[1].?);
    try std.testing.expect(rec1.psos[2].? != rec1.psos[0].?);
    try std.testing.expect(rec1.psos[3].? != rec1.psos[0].?);
    try std.testing.expect(rec1.psos[3].? != rec1.psos[2].?);

    // Second heap control source at the exact same address and length, different body (`1u + 3u`).
    const ctrl_src_2 = try ctrl_alloc.dupe(u8, "kernel void k(device uint* y [[buffer(0)]]) { y[0] = 1u + 3u; }");
    defer ctrl_alloc.free(ctrl_src_2);
    try std.testing.expectEqual(ctrl_src_1_addr, @intFromPtr(ctrl_src_2.ptr));
    try std.testing.expectEqual(base_src.len, ctrl_src_2.len);
    const cases_2 = [_]MutantExpectation{
        .{
            .patch = .{ .name = "mut_c", .site_class = .rounding, .needle = "1u + 3u", .replacement = "1u - 3u" },
            .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        },
    };
    var rec2: Rec = .{ .v2_buf = &v2_buf };
    try runGpuMutantSuiteWithFc(*Rec, reusing_alloc, &ctx, "reuse_ctrl_2", "k", ctrl_src_2, .mlx_safe, &fc_spec, &outs, &cases_2, &rec2, Dispatch.run);
    try std.testing.expect(rec2.psos[0].? != rec1.psos[0].?);
}

test "harness: evaluateMutantOutputs and control checks refuse MutantSurvived, mismatches, guards, duplicates, and ambiguous specs" {
    var v1_a = [_]u32{ 10, 20, 30, 40, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var v2_a = [_]u32{ 10, 20, 30, 40, SENTINEL_U32_V2, SENTINEL_U32_V2 };
    var v1_b = [_]u32{ 1, 2, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var v2_b = [_]u32{ 1, 2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };

    const g1a = makeHostGuardedU32(&v1_a, 4, false);
    const g2a = makeHostGuardedU32(&v2_a, 4, true);
    const g1b = makeHostGuardedU32(&v1_b, 4, false);
    const g2b = makeHostGuardedU32(&v2_b, 4, true);

    const outs = [_]OutputPair{
        .{ .name = "a", .v1 = g1a, .v2 = g2a },
        .{ .name = "b", .v1 = g1b, .v2 = g2b, .written_elems = 2 },
    };

    // 1. Positive control passes when exact, fails on mismatch, fails on guard write, fails on alt sentinel mismatch.
    try verifyAllOutputsExact(&outs, "ctrl_ok");
    v2_a[1] = 999;
    try std.testing.expectError(error.PositiveControlMismatch, verifyAllOutputsExact(&outs, "ctrl_bad"));
    v2_a[1] = 20;
    v2_a[5] = 777; // guard tail write
    try std.testing.expectError(error.GuardTailCorrupted, verifyAllOutputsExact(&outs, "ctrl_guard"));
    v2_a[5] = SENTINEL_U32_V2;
    // Alt sentinel control catches guard tail left at primary sentinel (outs[0]) AND unwritten
    // logical slot left at primary sentinel (outs[1]).
    try std.testing.expectError(error.GuardTailCorrupted, verifyAllOutputsControlWith(outs[0..1], .alt, "ctrl_alt_guard"));
    try std.testing.expectError(error.UnwrittenLogicalSlotModified, verifyAllOutputsControlWith(outs[1..2], .alt, "ctrl_alt_unwritten"));

    // 2. Ambiguous OutputPair setting BOTH written_mask and written_elems fails closed.
    const mask = [_]bool{ true, true, false, false };
    const ambig_outs = [_]OutputPair{
        .{ .name = "ambig", .v1 = g1b, .v2 = g2b, .written_elems = 2, .written_mask = &mask },
    };
    try std.testing.expectError(error.AmbiguousOutputWrittenSpec, verifyAllOutputsExact(&ambig_outs, "ambig"));

    // 3. MutantSurvived: no-write launch (all V2 sentinel) MUST fail.
    @memset(v2_a[0..4], SENTINEL_U32_V2);
    const dummy_patch: MutantPatch = .{ .name = "m", .site_class = .bounds, .needle = "a", .replacement = "b" };
    try std.testing.expectError(error.MutantSurvived, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
    }));

    // 4. MutantSurvived: mutant that writes V2 sentinel on slot 0 and matches v1 elsewhere -> 0 kills!
    v2_a[0] = SENTINEL_U32_V2;
    v2_a[1] = 20;
    v2_a[2] = 30;
    v2_a[3] = 40;
    try std.testing.expectError(error.MutantSurvived, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
    }));

    // 5. Independent per-output kill enforcement: killing output 0 alone MUST fail when both 0 and 1 require >= 1!
    v2_a[0] = 99;
    try std.testing.expectError(error.MutantSurvived, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{
            .{ .output_idx = 0, .min_kills = 1 },
            .{ .output_idx = 1, .min_kills = 1 },
        },
    }));

    // 6. Duplicate killed_outputs indices, overlap with unchanged_outputs, and duplicate site classes fail closed.
    try std.testing.expectError(error.DuplicateOutputIndex, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{
            .{ .output_idx = 0, .min_kills = 1 },
            .{ .output_idx = 0, .min_kills = 1 },
        },
        .min_total_kills = 2,
    }));
    try std.testing.expectError(error.OverlappingOutputExpectations, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        .unchanged_outputs = &.{0},
    }));
    const dup_class_cases = [_]MutantExpectation{
        .{ .patch = dummy_patch, .killed_outputs = &.{.{ .output_idx = 0 }} },
        .{ .patch = .{ .name = "m2", .site_class = .bounds, .needle = "c", .replacement = "d" }, .killed_outputs = &.{.{ .output_idx = 0 }} },
    };
    try std.testing.expectError(error.DuplicateMutantSiteClass, validateMutantSuiteSpecs(&outs, &dup_class_cases));

    // 7. Guard-tail corruption during mutant evaluation fails closed even when kills > 0.
    v2_b[5] = 1234;
    try std.testing.expectError(error.GuardTailCorrupted, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
    }));
    v2_b[5] = SENTINEL_U32_V2;
}

test "harness: zero_init_prefix outputs enforce zero unwritten slots, guard tails, and reject no-write mutants" {
    var v1_ht = [_]u32{ 0, 17, 0, 99, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var v2_ht = [_]u32{ 0, 17, 0, 99, SENTINEL_U32_V2, SENTINEL_U32_V2 };
    const mask = [_]bool{ false, true, false, true };
    const outs = [_]OutputPair{.{
        .name = "ht_key",
        .v1 = makeHostGuardedU32(&v1_ht, 4, false),
        .v2 = makeHostGuardedU32(&v2_ht, 4, true),
        .written_mask = &mask,
        .zero_init_prefix = true,
    }};
    try verifyAllOutputsExact(&outs, "zero_init_clean");

    // Unwritten slot modified from 0 -> fails closed.
    v2_ht[0] = 1;
    try std.testing.expectError(error.UnwrittenLogicalSlotModified, verifyAllOutputsExact(&outs, "zero_init_unwritten"));
    v2_ht[0] = 0;

    // Silent no-write mutant (all zeros) -> mut_written_cells == 0 -> MutantSurvived!
    const dummy_patch: MutantPatch = .{ .name = "zm", .site_class = .indexing, .needle = "a", .replacement = "b" };
    @memset(v2_ht[0..4], 0);
    try std.testing.expectError(error.MutantSurvived, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
    }));

    // Real non-zero mutation (shifted slot 1 -> slot 2) -> killed cleanly!
    v2_ht[2] = 17;
    v2_ht[3] = 99;
    const rep = try evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
    });
    try std.testing.expect(rep.strict_kills >= 2 and rep.mut_written_cells == 2);

    // Guard tail corruption still fails closed even on zero_init_prefix.
    v2_ht[5] = 0;
    try std.testing.expectError(error.GuardTailCorrupted, evaluateMutantOutputs(&outs, .{
        .patch = dummy_patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
    }));
}

test "harness: prefix and masked unwritten-slot checks catch unwritten writes and guard corruption" {
    var v1: [4 + 4]u32 = .{ 1, 2, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var v2: [4 + 4]u32 = .{ 1, 2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };

    try std.testing.expectEqual(@as(usize, 0), try compareSlicesPrefixAndUnwritten(u32, &v1, &v2, 4, 2, SENTINEL_U32_V1, SENTINEL_U32_V2, "clean"));

    v2[2] = 0;
    try std.testing.expectError(
        error.UnwrittenLogicalSlotModified,
        compareSlicesPrefixAndUnwritten(u32, &v1, &v2, 4, 2, SENTINEL_U32_V1, SENTINEL_U32_V2, "dirty_unwritten"),
    );
    v2[2] = SENTINEL_U32_V2;

    const mask = [_]bool{ true, false, true, false };
    var mv1: [4 + 2]u32 = .{ 5, SENTINEL_U32_V1, 9, SENTINEL_U32_V1, SENTINEL_U32_V1, SENTINEL_U32_V1 };
    var mv2: [4 + 2]u32 = .{ 5, SENTINEL_U32_V2, 9, SENTINEL_U32_V2, SENTINEL_U32_V2, SENTINEL_U32_V2 };
    try std.testing.expectEqual(@as(usize, 0), try compareSlicesMaskedAndUnwritten(u32, &mv1, &mv2, 4, &mask, SENTINEL_U32_V1, SENTINEL_U32_V2, "masked_clean"));

    mv2[3] = 42;
    try std.testing.expectError(
        error.UnwrittenLogicalSlotModified,
        compareSlicesMaskedAndUnwritten(u32, &mv1, &mv2, 4, &mask, SENTINEL_U32_V1, SENTINEL_U32_V2, "masked_dirty"),
    );
    mv2[3] = SENTINEL_U32_V2;
    mv1[5] = 0;
    try std.testing.expectError(
        error.GuardTailCorrupted,
        compareSlicesMaskedAndUnwritten(u32, &mv1, &mv2, 4, &mask, SENTINEL_U32_V1, SENTINEL_U32_V2, "masked_guard"),
    );
}

test "harness: strict buffer auditors refuse missing branches and generators reach all branches cleanly in Debug" {
    // 1. Router auditor negative tests: all-equal -50 row must NOT fire boundary_expert_zero
    //    (rank 255 >= 8) or exact_tie_top_k (uniform row), so assertAllReached fails!
    var neg_r: BranchTracker(RouterLogitBranch) = .{};
    var uniform_row: [256]f32 = @splat(-50.0);
    auditRouterLogitsF32(&uniform_row, 1, 256, 8, &neg_r);
    try std.testing.expectEqual(@as(usize, 1), neg_r.get(.extreme_negative_tie));
    try std.testing.expectEqual(@as(usize, 0), neg_r.get(.boundary_expert_zero));
    try std.testing.expectEqual(@as(usize, 1), neg_r.get(.boundary_expert_last));
    try std.testing.expectEqual(@as(usize, 0), neg_r.get(.exact_tie_top_k));
    try std.testing.expectError(error.UncoveredGateBranch, neg_r.assertAllReached("neg_router_uniform"));

    // 2. Route auditor negative tests:
    //    (a) Cold-only experts at c=32/33 with hot_thresh=64 must NOT fire hot-tile branches!
    //    (b) Random count collision on experts 1 & 2 (not planted 20 & 25) must NOT fire count_tie_planted_pair!
    //    (c) Inactive expert (c=0) with hot_thresh=1 must NOT fire cold_exact_thresh_m1!
    var neg_i: BranchTracker(RouteIndsBranch) = .{};
    var cold_only: [32 + 33 + 6]u32 = undefined;
    for (0..32) |k| cold_only[k] = 7;
    for (32..65) |k| cold_only[k] = 0;
    for (65..68) |k| cold_only[k] = 1;
    for (68..71) |k| cold_only[k] = 2;
    auditRouteInds(&cold_only, .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 32 }, &neg_i);
    try std.testing.expectEqual(@as(usize, 0), neg_i.get(.hot_exact_tile_multiple));
    try std.testing.expectEqual(@as(usize, 0), neg_i.get(.hot_partial_multi_tile));
    try std.testing.expectEqual(@as(usize, 0), neg_i.get(.hot_three_plus_tiles));
    try std.testing.expectEqual(@as(usize, 0), neg_i.get(.count_tie_planted_pair));
    try std.testing.expectError(error.UncoveredGateBranch, neg_i.assertAllReached("neg_route_cold"));

    var neg_th1: BranchTracker(RouteIndsBranch) = .{};
    const one_exp = [_]u32{5};
    auditRouteInds(&one_exp, .{ .e_cnt = 256, .hot_thresh = 1, .tile_bm = 32 }, &neg_th1);
    try std.testing.expectEqual(@as(usize, 0), neg_th1.get(.cold_exact_thresh_m1));

    // 3. Shared bf16 & f32 router logit generators reach ALL 7 branches (verified by strict auditor).
    var bf_tracker: BranchTracker(RouterLogitBranch) = .{};
    var bf_buf: [5 * 256]u16 = undefined;
    fillRouterLogitsBf16(&bf_buf, 5, 256, 8, 1234, .adversarial_all_edges, &bf_tracker);
    try bf_tracker.assertAllReached("router_bf16_all");

    var f32_tracker: BranchTracker(RouterLogitBranch) = .{};
    var f32_buf: [5 * 256]f32 = undefined;
    fillRouterLogitsF32(&f32_buf, 5, 256, 8, 5678, .adversarial_all_edges, &f32_tracker);
    try f32_tracker.assertAllReached("router_f32_all");

    // Prove recorded_with_ties row 0 diverges between sequential bf16 sum and f32 sum even at M=1.
    var rec_bf_tracker: BranchTracker(RouterLogitBranch) = .{};
    var rec_bf_buf: [256]u16 = undefined;
    fillRouterLogitsBf16(&rec_bf_buf, 1, 256, 8, 999, .recorded_with_ties, &rec_bf_tracker);
    var rec_sum_exp: f32 = 0.0;
    for (rec_bf_buf) |b| rec_sum_exp += @exp(bf16BitsToF32(b) - 9.5);
    const inv_se: f32 = 1.0 / rec_sum_exp;
    const top8_idx = [8]usize{ 0, 17, 49, 255, 3, 21, 88, 140 };
    var tot_bf: f32 = 0.0;
    var tot_f32: f32 = 0.0;
    for (top8_idx) |idx| {
        const w = bf16BitsToF32(f32ToBf16Bits(@exp(bf16BitsToF32(rec_bf_buf[idx]) - 9.5) * inv_se));
        tot_bf = bf16BitsToF32(f32ToBf16Bits(tot_bf + w));
        tot_f32 += w;
    }
    try std.testing.expect(f32ToBf16Bits(tot_bf) != f32ToBf16Bits(tot_f32));

    // 4. Shared route-index generator reaches ALL 12 branches for BOTH hybrid (th=4, bm=64)
    //    and prefill par (th=64, bm=32) with zero UB in Debug mode!
    const configs = [_]RouteIndsConfig{
        .{ .e_cnt = 256, .hot_thresh = 4, .tile_bm = 64, .seed = 101 },
        .{ .e_cnt = 256, .hot_thresh = 64, .tile_bm = 32, .seed = 202 },
    };
    const ps = [_]usize{ 1, 2, 7, 31, 99, 255, 256, 512, 1024, 2048, 4096 };
    const allocator = std.testing.allocator;
    for (configs) |cfg| {
        var ind_tracker: BranchTracker(RouteIndsBranch) = .{};
        for (ps) |p| {
            const buf = try allocator.alloc(u32, p);
            defer allocator.free(buf);
            fillRouteInds(buf, cfg, &ind_tracker);
        }
        try ind_tracker.assertAllReached("route_inds_all");
    }
}

fn makeHostGuardedU16(buf: []u16, logical_elems: usize, dtype: qs.DType, is_v2: bool) GuardedTensor {
    const raw = qs.Tensor.initContiguous(null, 0, @ptrCast(buf.ptr), &.{@intCast(buf.len)}, dtype) catch unreachable;
    const view = qs.Tensor.initContiguous(null, 0, @ptrCast(buf.ptr), &.{@intCast(logical_elems)}, dtype) catch unreachable;
    return .{
        .raw = raw,
        .view = view,
        .elems = logical_elems,
        .dtype = dtype,
        .is_v2 = is_v2,
    };
}

test "harness: float16 GuardedTensor checks exactness, mismatches, guard tails, and mutant kills" {
    var v1_f16 = [_]u16{ 0x3C00, 0x4000, 0xBC00, 0x0000, SENTINEL_BF16_V1, SENTINEL_BF16_V1 };
    var v2_f16 = [_]u16{ 0x3C00, 0x4000, 0xBC00, 0x0000, SENTINEL_BF16_V2, SENTINEL_BF16_V2 };
    const g1 = makeHostGuardedU16(&v1_f16, 4, .float16, false);
    const g2 = makeHostGuardedU16(&v2_f16, 4, .float16, true);
    const outs = [_]OutputPair{.{ .name = "x_rot_f16", .v1 = g1, .v2 = g2 }};

    try verifyAllOutputsExact(&outs, "f16_ok");
    v2_f16[1] = 0x4001; // 1-ULP mismatch
    try std.testing.expectError(error.PositiveControlMismatch, verifyAllOutputsExact(&outs, "f16_mismatch"));
    const patch: MutantPatch = .{ .name = "f16_mut", .site_class = .rounding, .needle = "a", .replacement = "b" };
    _ = try evaluateMutantOutputs(&outs, .{
        .patch = patch,
        .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
        .min_total_kills = 1,
    });
    v2_f16[1] = 0x4000;
    v2_f16[5] = 0x1234; // guard tail corruption
    try std.testing.expectError(error.GuardTailCorrupted, verifyAllOutputsExact(&outs, "f16_guard"));
    v2_f16[5] = SENTINEL_BF16_V2;
    try std.testing.expectError(error.GuardTailCorrupted, verifyAllOutputsControlWith(&outs, .alt, "f16_alt_guard"));
}

test "harness: standard speed gate interface fails closed without -Dmicrobench and enforces per-row rules with it" {
    // Structural compile-time contract: SpeedGate.finish's expected_rows parameter MUST be comptime
    // so finish(rows_recorded) / finish(timed_rows) cannot compile. In Zig 0.17.1, a function with
    // all concrete param_types is generic iff at least one parameter is comptime.
    const finish_fn = @typeInfo(@TypeOf(SpeedGate.finish)).@"fn";
    comptime {
        if (!finish_fn.is_generic or finish_fn.param_types.len != 3 or
            finish_fn.param_types[0] != *const SpeedGate or
            finish_fn.param_types[1] != usize or
            finish_fn.param_types[2] != []const u8)
        {
            @compileError("SpeedGate.finish expected_rows parameter must be comptime usize");
        }
    }
    const visited_fn = @typeInfo(@TypeOf(expectVisitedShapes)).@"fn";
    comptime {
        if (!visited_fn.is_generic or visited_fn.param_types.len != 2 or
            visited_fn.param_types[0] != usize or
            visited_fn.param_types[1] != usize)
        {
            @compileError("expectVisitedShapes expected_shapes parameter must be comptime usize");
        }
    }
    try expectVisitedShapes(3, 3);
    try std.testing.expectError(error.TestExpectedEqual, expectVisitedShapes(3, 2));

    if (comptime !has_microbench) {
        try std.testing.expectError(error.MicrobenchRequired, initSpeedGate());
        try std.testing.expectError(error.MicrobenchRequired, doneSpeedGate());
        var g: SpeedGate = .{ .quiet = true };
        try std.testing.expectError(error.MicrobenchRequired, g.finish(1, "stub"));
        return;
    }

    // With -Dmicrobench supplied, SpeedGate enforces every row alone (no weights, no offsetting, 0.5% noise cap).
    const mk = struct {
        fn row(label: []const u8, old_ns: f64, new_ns: f64, loss: f64, noise: f64) GateRow {
            const v = mb.classifyGateMetrics(old_ns, new_ns, loss, noise, mb.default_gate_max_noise, 16, mb.default_gate_rounds);
            return .{
                .label = label,
                .old_ns = old_ns,
                .new_ns = new_ns,
                .diff_ns = new_ns - old_ns,
                .median_loss = loss,
                .noise = noise,
                .max_noise = mb.default_gate_max_noise,
                .old_iqr_frac = 0.001,
                .new_iqr_frac = 0.001,
                .batch = 16,
                .rounds = mb.default_gate_rounds,
                .attempts = 1,
                .verdict = v,
            };
        }
    }.row;

    // A planted 1% slow row beside a 10x faster row MUST STILL FAIL.
    var g_bad: SpeedGate = .{ .quiet = true };
    _ = g_bad.record(mk("fast_row", 1_000_000, 100_000, -0.90, 0.001));
    _ = g_bad.record(mk("slow_1pct", 10_000, 10_100, 0.010, 0.003));
    try std.testing.expectError(error.SpeedGateRegression, g_bad.finish(2, "no_offset"));

    // Noise > 0.5% MUST FAIL even when faster.
    var g_noisy: SpeedGate = .{ .quiet = true };
    _ = g_noisy.record(mk("noisy_fast", 10_000, 8_000, -0.20, 0.006));
    try std.testing.expectError(error.SpeedGateNoiseTooHigh, g_noisy.finish(1, "noisy_fail"));

    // Equal / noise-within-limit rows PASS; dropped or extra row count fails closed with IncompleteGateRowCount.
    var g_ok: SpeedGate = .{ .quiet = true };
    _ = g_ok.record(mk("ok1", 10_000, 10_020, 0.002, 0.003));
    _ = g_ok.record(mk("ok2", 10_000, 9_500, -0.05, 0.002));
    try g_ok.finish(2, "ok");
    try std.testing.expectError(error.IncompleteGateRowCount, g_ok.finish(3, "dropped_row"));
    try std.testing.expectError(error.IncompleteGateRowCount, g_ok.finish(1, "extra_row"));
}

test "harness: single TSV-generated MATH_MODE reader positive and negative cases" {
    // Positive: v2_graph, base_name, pipeline prefix (>255-char GDN), record_line, kernel name.
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForV2Graph("hc_prefill_write_down_split_inj_f16"));
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForBaseName("hint4l_moe_hot_s1_ws_bf16"));
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForBaseName("msv_q4dflash2_dyn_conv_v2"));
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForPipelinePrefix("qs_ck_tnx_gdn_verify_1disp_fused_ab_final_"));
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForKernelName("tnx_gdn_verify_1disp_fused_ab_final"));
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForKernelName("hint4l_moe_grouped_gemv_fast"));
    try std.testing.expectEqual(qs.MathMode.mlx_safe, try servedMathModeForRecordLine(16));
    // Builtin fast/precise rows preserve their exact recorded TSV MATH_MODE.
    try std.testing.expectEqual(qs.MathMode.fast, try servedMathModeForRecordLine(8));
    try std.testing.expectEqual(qs.MathMode.precise, try servedMathModeForRecordLine(13));

    // Negative fail-closed: empty keys, unknown names, conflicting `<builtin>`, missing line.
    try std.testing.expectError(error.EmptyLookupKey, served_table.mathModeForV2Graph(""));
    try std.testing.expectError(error.EmptyLookupKey, servedMathModeForBaseName(""));
    try std.testing.expectError(error.EmptyLookupKey, servedMathModeForPipeline(""));
    try std.testing.expectError(error.EmptyLookupKey, servedMathModeForPipelinePrefix(""));
    try std.testing.expectError(error.UnknownServedV2Graph, servedMathModeForV2Graph("no_such_v2_graph"));
    try std.testing.expectError(error.UnknownServedBaseName, servedMathModeForBaseName("no_such_base_name"));
    try std.testing.expectError(error.UnknownServedPipeline, servedMathModeForKernelName("no_such_kernel"));
    try std.testing.expectError(error.ConflictingServedMathMode, servedMathModeForBaseName("<builtin>"));
    try std.testing.expectError(error.ConflictingServedMathMode, servedMathModeForKernelName("<builtin>"));
    try std.testing.expectError(error.UnknownServedRecordLine, servedMathModeForRecordLine(0));
}

// ── Shared HINT4L Server Unpack Reference & Host Contract Verification ───────

pub const QSRV_UNPACK_FN_NAME: [:0]const u8 = "qs_fus__qwen4_hint4l_unpack_g16_u64";

pub const QSRV_UNPACK_MSL: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup>
    \\using namespace metal;
    \\constant int8_t QSRV_HINT4_LUT_G16[256] = {
    \\     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
    \\     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
    \\     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
    \\     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
    \\     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
    \\     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
    \\     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
    \\     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
    \\     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
    \\     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    \\    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
    \\     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    \\    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    \\    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    \\    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    \\    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
    \\};
    \\struct QsrvUnpackParams { uint total_rows; uint k_dim; };
++ "\nkernel void " ++ QSRV_UNPACK_FN_NAME ++ "(\n" ++
    \\    const device uint2* w_pack [[buffer(0)]],
    \\    const device ulong* m_scales [[buffer(1)]],
    \\    device uint4* q_out [[buffer(2)]],
    \\    constant QsrvUnpackParams& p [[buffer(3)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]],
    \\    uint simd_lane [[thread_index_in_simdgroup]],
    \\    uint simd_id [[simdgroup_index_in_threadgroup]])
    \\{
    \\    const uint lane = simd_lane;
    \\    const uint tid = simd_id * 32u + lane;
    \\    const size_t total_chunks16 = size_t(p.total_rows) * (size_t(p.k_dim) >> 4);
    \\    threadgroup ushort lut_u16[4096] __attribute__((aligned(16)));
    \\    {
    \\        const uint lo_nib = tid & 0xFu;
    \\        const uint hi_nib = tid >> 4;
    \\#pragma clang loop unroll(full)
    \\        for (uint m = 0u; m < 16u; ++m) {
    \\            const uint base_m = m << 4;
    \\            const uchar v0 = uchar(QSRV_HINT4_LUT_G16[base_m | lo_nib]);
    \\            const uchar v1 = uchar(QSRV_HINT4_LUT_G16[base_m | hi_nib]);
    \\            lut_u16[(m << 8) | tid] = ushort(v0) | (ushort(v1) << 8);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    constexpr uint CHUNKS16_PER_THREAD = 32u;
    \\    const size_t base16 = size_t(tgid.x) * (256u * CHUNKS16_PER_THREAD) + size_t(tid);
    \\    const size_t sg_base16 = base16 - size_t(lane);
    \\    const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;
    \\    if (fast_full) {
    \\        const ushort sg_half = ushort(lane >> 4);
    \\        const uint m_sh = (lane & 15u) << 2;
    \\        uint2 pw_cur = w_pack[base16];
    \\        const size_t m_word0 = sg_base16 >> 4;
    \\        uint2 mu_cur = (lane < 2u) ? as_type<uint2>(m_scales[m_word0 + lane]) : uint2(0u);
    \\#pragma clang loop unroll_count(4)
    \\        for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    \\            const size_t idx16 = base16 + size_t(u) * 256u;
    \\            uint2 pw_nxt = uint2(0u);
    \\            uint2 mu_nxt = uint2(0u);
    \\            if (u + 1u < CHUNKS16_PER_THREAD) {
    \\                const size_t nxt16 = idx16 + 256u;
    \\                pw_nxt = w_pack[nxt16];
    \\                const size_t m_word_nxt = (sg_base16 + size_t(u + 1u) * 256u) >> 4;
    \\                mu_nxt = (lane < 2u) ? as_type<uint2>(m_scales[m_word_nxt + lane]) : uint2(0u);
    \\            }
    \\            const uint2 mu_bcast = simd_shuffle(mu_cur, sg_half);
    \\            const ulong m64 = as_type<ulong>(mu_bcast);
    \\            const uint m4 = uint((m64 >> m_sh) & 0xFul);
    \\            const threadgroup ushort* t = lut_u16 + (m4 << 8);
    \\            const uint a_w = pw_cur.x;
    \\            const uint b_w = pw_cur.y;
    \\            const uint p0 = uint(t[a_w & 0xFFu]) | (uint(t[(a_w >> 8) & 0xFFu]) << 16);
    \\            const uint p1 = uint(t[(a_w >> 16) & 0xFFu]) | (uint(t[a_w >> 24]) << 16);
    \\            const uint p2 = uint(t[b_w & 0xFFu]) | (uint(t[(b_w >> 8) & 0xFFu]) << 16);
    \\            const uint p3 = uint(t[(b_w >> 16) & 0xFFu]) | (uint(t[b_w >> 24]) << 16);
    \\            q_out[idx16] = uint4(p0, p1, p2, p3);
    \\            pw_cur = pw_nxt;
    \\            mu_cur = mu_nxt;
    \\        }
    \\    } else {
    \\        for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
    \\            const size_t idx16 = base16 + size_t(u) * 256u;
    \\            const bool valid = (idx16 < total_chunks16);
    \\            const uint2 pw = valid ? w_pack[idx16] : uint2(0u);
    \\            const ulong m64 = valid ? m_scales[idx16 >> 4] : 0ul;
    \\            const uint m4 = uint((m64 >> ((idx16 & 15u) << 2)) & 0xFul);
    \\            const threadgroup ushort* t = lut_u16 + (m4 << 8);
    \\            const uint a_w = pw.x;
    \\            const uint b_w = pw.y;
    \\            const uint p0 = uint(t[a_w & 0xFFu]) | (uint(t[(a_w >> 8) & 0xFFu]) << 16);
    \\            const uint p1 = uint(t[(a_w >> 16) & 0xFFu]) | (uint(t[a_w >> 24]) << 16);
    \\            const uint p2 = uint(t[b_w & 0xFFu]) | (uint(t[(b_w >> 8) & 0xFFu]) << 16);
    \\            const uint p3 = uint(t[(b_w >> 16) & 0xFFu]) | (uint(t[b_w >> 24]) << 16);
    \\            if (valid) q_out[idx16] = uint4(p0, p1, p2, p3);
    \\        }
    \\    }
    \\}
;

/// One buffer of a hand-written reference kernel: the single owner of its slot, access, dtype,
/// rank and MSL pointer type.
pub const RefArg = struct {
    slot: u32,
    ro: bool,
    rank: u8,
    dtype: qs.DType,
    metal_type: []const u8,
    /// `true` accepts a view whose rows are longer than its width.
    strided_rows: bool = false,
};

pub const RefRoute = enum { metal };

/// Needed elements = the full extent of every tensor, for kernels launched from tensor shapes alone.
pub fn refShapeElems(comptime Arg: type) fn (*const qs.op_contract.Facts(Arg), void) qs.op_contract.Error!std.EnumArray(Arg, u64) {
    return struct {
        fn run(facts: *const qs.op_contract.Facts(Arg), _: void) qs.op_contract.Error!std.EnumArray(Arg, u64) {
            var elems: std.EnumArray(Arg, u64) = .initFill(0);
            for (std.enums.values(Arg)) |tag| {
                const af = facts.get(tag) orelse return error.InvalidShape;
                var n: u64 = 1;
                for (0..af.ndim) |di| n = try qs.op_contract.checkedMulU64(n, try qs.op_contract.checkedPosDimU32(af.shape[di]));
                elems.set(tag, n);
            }
            return elems;
        }
    }.run;
}

/// Contract, buffer binds and MSL signature check of one reference launcher, all derived from
/// `fn_names` and `table` so they cannot drift. `neededElems` maps the launch parameters to the
/// elements the kernel touches; validation refuses a launch that exceeds a buffer.
pub fn RefLauncher(
    comptime Arg: type,
    comptime Launch: type,
    comptime fn_names: []const [:0]const u8,
    comptime table: std.EnumArray(Arg, RefArg),
    comptime neededElems: fn (*const qs.op_contract.Facts(Arg), Launch) qs.op_contract.Error!std.EnumArray(Arg, u64),
) type {
    return struct {
        pub const Facts = qs.op_contract.Facts(Arg);
        pub const Tensors = std.EnumArray(Arg, qs.Tensor);

        const CONTRACT: qs.op_contract.OpContract(Arg, RefRoute, Launch, void) = .{
            .args = args: {
                var out: std.EnumArray(Arg, qs.op_contract.ArgContract(RefRoute)) = undefined;
                for (std.enums.values(Arg)) |tag| {
                    const a = table.get(tag);
                    out.set(tag, .{
                        .role = if (a.ro) .buffer_ro else .buffer_wo,
                        .required = true,
                        .rank = qs.op_contract.Rank.exact(a.rank),
                        .dtypes = qs.op_contract.DTypeSet.only(a.dtype),
                        .dtype_as = null,
                        .layout = .init(.{ .metal = if (a.strided_rows) .inner_unit else .row_contiguous }),
                        .extent = .at_least,
                        .in_place_with = null,
                    });
                }
                break :args out;
            },
            .kernels = .init(.{ .metal = fn_names }),
            .dims = struct {
                fn run(facts: *const Facts, launch: Launch) qs.op_contract.Error!qs.op_contract.Need(Arg, void) {
                    return .{ .dims = {}, .elems = try neededElems(facts, launch) };
                }
            }.run,
        };

        pub fn ticketFor(facts: *const Facts, launch: Launch) !qs.op_contract.DispatchTicket {
            const v = try qs.op_contract.validate(&CONTRACT, .metal, facts, launch);
            return v.ticket();
        }

        pub fn ticketForTensors(tensors: Tensors, launch: Launch) !qs.op_contract.DispatchTicket {
            var facts: Facts = undefined;
            for (std.enums.values(Arg)) |tag| facts.set(tag, tensors.get(tag).facts());
            return ticketFor(&facts, launch);
        }

        pub fn bindTensors(enc: *qs.Encoder, tensors: Tensors) !void {
            for (std.enums.values(Arg)) |tag| {
                const a = table.get(tag);
                if (a.ro) {
                    try enc.setTensorReadOnly(tensors.get(tag), a.slot);
                } else {
                    try enc.setTensor(tensors.get(tag), a.slot);
                }
            }
        }

        pub fn expectMslSignature(msl_src: []const u8) !void {
            for (fn_names) |fn_name| {
                for (table.values) |a| try expectMslBufferSlot(msl_src, fn_name, a);
            }
        }
    };
}

pub const QsrvUnpackArg = enum { w_pack, ms, q_out };
pub const QsrvUnpackLaunch = struct { total_rows: u32, k_dim: u32 };

/// The kernel reads 8 packed bytes and writes 16 codes per chunk of 16, and reads one 64-bit
/// scale word per 16 chunks.
fn qsrvUnpackElems(_: *const qs.op_contract.Facts(QsrvUnpackArg), p: QsrvUnpackLaunch) qs.op_contract.Error!std.EnumArray(QsrvUnpackArg, u64) {
    if (p.total_rows == 0 or p.k_dim == 0 or p.k_dim % 16 != 0) return error.InvalidShape;
    const chunks16 = @as(u64, p.total_rows) * (p.k_dim / 16);
    return .init(.{
        .w_pack = chunks16 * 8,
        .ms = (chunks16 + 15) / 16,
        .q_out = chunks16 * 16,
    });
}

pub const QsrvUnpack = RefLauncher(QsrvUnpackArg, QsrvUnpackLaunch, &.{QSRV_UNPACK_FN_NAME}, .init(.{
    .w_pack = .{ .slot = 0, .ro = true, .rank = 3, .dtype = .uint8, .metal_type = "uint2" },
    .ms = .{ .slot = 1, .ro = true, .rank = 3, .dtype = .uint64, .metal_type = "ulong" },
    .q_out = .{ .slot = 2, .ro = false, .rank = 3, .dtype = .int8, .metal_type = "uint4" },
}), qsrvUnpackElems);

pub fn encodeQsrvUnpack(
    enc: *qs.Encoder,
    pso: qs.Pipeline,
    w_pack: qs.Tensor,
    ms: qs.Tensor,
    q_out: qs.Tensor,
    total_rows: u32,
    k_dim: u32,
) !void {
    const tensors: QsrvUnpack.Tensors = .init(.{ .w_pack = w_pack, .ms = ms, .q_out = q_out });
    const ticket = try QsrvUnpack.ticketForTensors(tensors, .{ .total_rows = total_rows, .k_dim = k_dim });
    const p: [2]u32 = .{ total_rows, k_dim };
    const total_chunks16: u64 = @as(u64, total_rows) * @as(u64, k_dim / 16);
    const chunks_per_tg: u64 = 256 * 32;
    const n_tg: u32 = @intCast((total_chunks16 + chunks_per_tg - 1) / chunks_per_tg);
    try enc.bindPipeline(ticket, pso);
    try QsrvUnpack.bindTensors(enc, tensors);
    try enc.setValue([2]u32, &p, 3);
    try enc.launchThreadgroups(ticket, .{ n_tg, 1, 1 }, .{ 256, 1, 1 });
}

/// CPU-only simulated single-buffer arena matching `qs.Arena` (256-byte aligned sub-allocations
/// sharing one `buffer_id`) so host tests exercise `op_contract.validate` aliasing checks without a GPU.
pub const HostArena = struct {
    buffer_id: usize = 0x1000,
    cursor: usize = 0,

    pub fn allocFacts(self: *HostArena, shape: []const i32, dtype: qs.DType) qs.op_contract.ArgFacts {
        const off = std.mem.alignForward(usize, self.cursor, 256);
        var elems: usize = 1;
        for (shape) |d| elems *= @intCast(d);
        self.cursor = off + elems * dtype.byteSize();
        return makeContiguousArgFacts(shape, dtype, self.buffer_id, off);
    }
};

pub fn makeContiguousArgFacts(
    shape: []const i32,
    dtype: qs.DType,
    buffer_id: usize,
    byte_offset: usize,
) qs.op_contract.ArgFacts {
    var af: qs.op_contract.ArgFacts = .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = @splat(0),
        .strides = @splat(0),
        .buffer_id = buffer_id,
        .byte_offset = byte_offset,
    };
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        af.shape[i] = shape[i];
        af.strides[i] = stride;
        stride *= @as(i64, shape[i]);
    }
    return af;
}

/// Host-only signature verifier: parses `kernel void <fn_name>(...)` in `msl_src` and asserts
/// that the `[[buffer(slot)]]` parameter matches its expected `const device`/`device` qualifier
/// and Metal pointer element type.
fn expectMslBufferSlot(msl_src: []const u8, fn_name: []const u8, expected: RefArg) !void {
    var sig_buf: [160]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&sig_buf, "kernel void {s}(", .{fn_name});
    const start = std.mem.indexOf(u8, msl_src, prefix) orelse return error.MslKernelNotFound;
    const params_start = start + prefix.len;
    var depth: usize = 1;
    var pos: usize = params_start;
    while (pos < msl_src.len and depth > 0) : (pos += 1) {
        if (msl_src[pos] == '(') {
            depth += 1;
        } else if (msl_src[pos] == ')') {
            depth -= 1;
        }
    }
    if (depth != 0) return error.MslKernelMalformed;
    const params = msl_src[params_start .. pos - 1];

    var tag_buf: [32]u8 = undefined;
    const tag = try std.fmt.bufPrint(&tag_buf, "[[buffer({d})]]", .{expected.slot});
    const tag_pos = std.mem.indexOf(u8, params, tag) orelse return error.MslBufferSlotMissing;
    const param_start = if (std.mem.lastIndexOfScalar(u8, params[0..tag_pos], ',')) |c| c + 1 else 0;
    const decl = std.mem.trim(u8, params[param_start..tag_pos], " \t\r\n");
    var want_buf: [96]u8 = undefined;
    const want = try std.fmt.bufPrint(&want_buf, "{s}device {s}*", .{ if (expected.ro) "const " else "", expected.metal_type });
    if (!std.mem.startsWith(u8, decl, want)) return error.MslBufferSlotTypeMismatch;
}

test "harness: QsrvUnpack matches its MSL signature and refuses wrong dtype, kernel or launch dims" {
    try QsrvUnpack.expectMslSignature(QSRV_UNPACK_MSL);

    var arena: HostArena = .{};
    const launch: QsrvUnpackLaunch = .{ .total_rows = 64, .k_dim = 2048 };
    const good: QsrvUnpack.Facts = .init(.{
        .w_pack = arena.allocFacts(&.{ 4, 16, 1024 }, .uint8),
        .ms = arena.allocFacts(&.{ 4, 16, 8 }, .uint64),
        .q_out = arena.allocFacts(&.{ 4, 16, 2048 }, .int8),
    });
    const ticket = try QsrvUnpack.ticketFor(&good, launch);
    try qs.op_contract.checkBind(ticket, qs.op_contract.kernelId(QSRV_UNPACK_FN_NAME));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        qs.op_contract.checkBind(ticket, qs.op_contract.kernelId("wrong_unpack_kernel")),
    );

    for ([_]QsrvUnpackLaunch{
        .{ .total_rows = 65, .k_dim = 2048 },
        .{ .total_rows = 64, .k_dim = 2064 },
        .{ .total_rows = 64, .k_dim = 2040 },
        .{ .total_rows = 0, .k_dim = 2048 },
        .{ .total_rows = std.math.maxInt(u32), .k_dim = std.math.maxInt(u32) - 15 },
    }) |bad_launch| {
        try std.testing.expectError(error.InvalidShape, QsrvUnpack.ticketFor(&good, bad_launch));
    }
    // Each buffer one row short on its own.
    for ([_]struct { arg: QsrvUnpackArg, width: i32, dtype: qs.DType }{
        .{ .arg = .w_pack, .width = 1024, .dtype = .uint8 },
        .{ .arg = .ms, .width = 8, .dtype = .uint64 },
        .{ .arg = .q_out, .width = 2048, .dtype = .int8 },
    }) |c| {
        var short = good;
        short.set(c.arg, arena.allocFacts(&.{ 1, 63, c.width }, c.dtype));
        try std.testing.expectError(error.InvalidShape, QsrvUnpack.ticketFor(&short, launch));
    }

    // Negative: `.uint8` for `ms` MUST fail closed on CPU.
    var bad_ms = good;
    bad_ms.set(.ms, arena.allocFacts(&.{ 4, 16, 8 }, .uint8));
    try std.testing.expectError(error.InvalidDType, QsrvUnpack.ticketFor(&bad_ms, launch));
}

// ============================================================================
// 5. Permanent Audit: Forbid Address-Keyed PipelineCache Calls on Runtime MSL
// ============================================================================

const RuntimeCompileAuditError = error{
    StaticCompileInTests,
    RuntimeSourceInBundleCompile,
};

fn isAuditIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or
        (ch >= 'A' and ch <= 'Z') or
        (ch >= '0' and ch <= '9') or
        ch == '_';
}

fn stripZigCommentsAndStrings(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out = try allocator.alloc(u8, src.len);
    var i: usize = 0;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '/' and i + 1 < src.len and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) out[i] = ' ';
            continue;
        }
        if (ch == '\\' and i + 1 < src.len and src[i + 1] == '\\') {
            while (i < src.len and src[i] != '\n') : (i += 1) out[i] = ' ';
            continue;
        }
        if (ch == '"' or ch == '\'') {
            const q = ch;
            out[i] = ' ';
            i += 1;
            while (i < src.len) {
                const c = src[i];
                out[i] = if (c == '\n') '\n' else ' ';
                i += 1;
                if (c == '\\' and i < src.len) {
                    out[i] = if (src[i] == '\n') '\n' else ' ';
                    i += 1;
                } else if (c == q) {
                    break;
                }
            }
            continue;
        }
        out[i] = ch;
        i += 1;
    }
    return out;
}

/// Collects file-scope `const <Name> [: ...] = ("..." | \\... | @embedFile(...) | comptime ...)`
/// identifiers whose storage is guaranteed immutable static data for the life of the process.
fn collectTopLevelStaticStringConsts(allocator: std.mem.Allocator, src: []const u8) !std.StringHashMap(void) {
    var map = std.StringHashMap(void).init(allocator);
    errdefer map.deinit();

    var i: usize = 0;
    while (i < src.len) {
        const line_start = i;
        const nl = std.mem.indexOfScalarPos(u8, src, i, '\n') orelse src.len;
        const line = src[line_start..nl];
        i = if (nl < src.len) nl + 1 else src.len;

        // Top-level only (column 0).
        const rest: []const u8 = if (std.mem.startsWith(u8, line, "pub const "))
            line["pub const ".len..]
        else if (std.mem.startsWith(u8, line, "const "))
            line["const ".len..]
        else
            continue;

        var n_end: usize = 0;
        while (n_end < rest.len and isAuditIdentChar(rest[n_end])) : (n_end += 1) {}
        if (n_end == 0) continue;
        const name = rest[0..n_end];

        const eq_rel = std.mem.indexOfScalarPos(u8, rest, n_end, '=') orelse continue;
        const eq_abs = (line_start + (line.len - rest.len)) + eq_rel;
        var rhs = eq_abs + 1;
        while (rhs < src.len and (src[rhs] == ' ' or src[rhs] == '\t' or src[rhs] == '\r' or src[rhs] == '\n')) : (rhs += 1) {}
        if (rhs >= src.len) continue;

        const is_static_rhs = blk: {
            if (src[rhs] == '"' or
                (src[rhs] == '\\' and rhs + 1 < src.len and src[rhs + 1] == '\\') or
                std.mem.startsWith(u8, src[rhs..], "@embedFile(") or
                std.mem.startsWith(u8, src[rhs..], "comptime ") or
                std.mem.startsWith(u8, src[rhs..], "catalog.metal_units.") or
                std.mem.startsWith(u8, src[rhs..], "quickgroup_catalog.metal_units."))
            {
                break :blk true;
            }
            // Transitive comptime concatenation of an earlier top-level static string const (`H ++ ...`).
            var id_end = rhs;
            while (id_end < src.len and isAuditIdentChar(src[id_end])) : (id_end += 1) {}
            if (id_end > rhs and map.contains(src[rhs..id_end])) {
                var after = id_end;
                while (after < src.len and (src[after] == ' ' or src[after] == '\t' or src[after] == '\r' or src[after] == '\n')) : (after += 1) {}
                if (after + 1 < src.len and src[after] == '+' and src[after + 1] == '+') break :blk true;
            }
            break :blk false;
        };
        if (is_static_rhs) {
            try map.put(name, {});
        }
    }
    return map;
}

fn findBalancedClose(code: []const u8, open_idx: usize, open_ch: u8, close_ch: u8) ?usize {
    var depth: usize = 0;
    var i: usize = open_idx;
    while (i < code.len) : (i += 1) {
        if (code[i] == open_ch) {
            depth += 1;
        } else if (code[i] == close_ch) {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

fn lineNumberAt(src: []const u8, byte_idx: usize) usize {
    return 1 + std.mem.count(u8, src[0..@min(byte_idx, src.len)], "\n");
}

fn extractMslSourceFieldRange(code: []const u8, struct_start: usize, struct_end: usize) ?struct { start: usize, end: usize } {
    var pos: usize = struct_start + 1;
    var depth: usize = 0;
    while (pos < struct_end) : (pos += 1) {
        const ch = code[pos];
        if (ch == '{' or ch == '(' or ch == '[') {
            depth += 1;
            continue;
        }
        if (ch == '}' or ch == ')' or ch == ']') {
            if (depth > 0) depth -= 1;
            continue;
        }
        if (depth == 0 and std.mem.startsWith(u8, code[pos..struct_end], ".msl_source")) {
            const after_name = pos + ".msl_source".len;
            if (after_name < struct_end and isAuditIdentChar(code[after_name])) continue;
            var p = after_name;
            while (p < struct_end and (code[p] == ' ' or code[p] == '\t' or code[p] == '\r' or code[p] == '\n')) : (p += 1) {}
            if (p >= struct_end or code[p] != '=') continue;
            p += 1;
            while (p < struct_end and (code[p] == ' ' or code[p] == '\t' or code[p] == '\r' or code[p] == '\n')) : (p += 1) {}
            const val_start = p;
            var vdepth: usize = 0;
            while (p < struct_end) : (p += 1) {
                const vc = code[p];
                if (vc == '(' or vc == '{' or vc == '[') {
                    vdepth += 1;
                } else if (vc == ')' or vc == '}' or vc == ']') {
                    if (vdepth == 0) break;
                    vdepth -= 1;
                } else if (vc == ',' and vdepth == 0) {
                    break;
                }
            }
            var val_end = p;
            while (val_end > val_start and (code[val_end - 1] == ' ' or code[val_end - 1] == '\t' or code[val_end - 1] == '\r' or code[val_end - 1] == '\n')) : (val_end -= 1) {}
            return .{ .start = val_start, .end = val_end };
        }
    }
    return null;
}

fn isProvenStaticMslExpr(
    raw_src: []const u8,
    stripped: []const u8,
    range_start: usize,
    range_end: usize,
    static_consts: *const std.StringHashMap(void),
) bool {
    // Check raw_src first in case the value is a string/multiline literal (which `stripped` blanked).
    var rs = range_start;
    while (rs < raw_src.len and (raw_src[rs] == ' ' or raw_src[rs] == '\t' or raw_src[rs] == '\r' or raw_src[rs] == '\n')) : (rs += 1) {}
    if (rs < raw_src.len) {
        if (raw_src[rs] == '"') return true;
        if (raw_src[rs] == '\\' and rs + 1 < raw_src.len and raw_src[rs + 1] == '\\') return true;
    }

    const expr = std.mem.trim(u8, stripped[range_start..range_end], " \t\r\n");
    if (expr.len == 0) return false;
    if (std.mem.startsWith(u8, expr, "fusion_gen.")) return true;
    if (std.mem.startsWith(u8, expr, "catalog.metal_units.get(")) return true;
    if (std.mem.startsWith(u8, expr, "quickgroup_catalog.metal_units.get(")) return true;
    if (std.mem.startsWith(u8, expr, "harness.")) return true;
    if (std.mem.startsWith(u8, expr, "comptime ")) return true;
    if (static_consts.contains(expr)) return true;
    return false;
}

fn checkLocalBundleInitStatic(
    raw_src: []const u8,
    code: []const u8,
    call_pos: usize,
    ident: []const u8,
    static_consts: *const std.StringHashMap(void),
    rel: []const u8,
) !void {
    // Scan backwards up to 4 KiB before the call for `const <ident> [: ...] = .{ ... }`
    // so local temporary bundles built from heap MSL cannot bypass the inline-struct check.
    const scan_start = call_pos -| 4096;
    var p = scan_start;
    while (std.mem.indexOfPos(u8, code[0..call_pos], p, ident)) |at| {
        p = at + ident.len;
        const prev_ok = (at == 0) or !isAuditIdentChar(code[at - 1]);
        const next_ok = (p >= code.len) or !isAuditIdentChar(code[p]);
        if (!prev_ok or !next_ok) continue;

        // Require `const ` or `var ` immediately preceding `ident`.
        var k = at;
        while (k > 0 and (code[k - 1] == ' ' or code[k - 1] == '\t')) : (k -= 1) {}
        const is_decl =
            (k >= 5 and std.mem.eql(u8, code[k - 5 .. k], "const") and (k == 5 or !isAuditIdentChar(code[k - 6]))) or
            (k >= 3 and std.mem.eql(u8, code[k - 3 .. k], "var") and (k == 3 or !isAuditIdentChar(code[k - 4])));
        if (!is_decl) continue;

        // Find `= .{` on this declaration before `;`.
        const semi = std.mem.indexOfScalarPos(u8, code[0..call_pos], p, ';') orelse call_pos;
        const eq = std.mem.indexOfScalarPos(u8, code[0..semi], p, '=') orelse continue;
        var rhs = eq + 1;
        while (rhs < semi and (code[rhs] == ' ' or code[rhs] == '\t' or code[rhs] == '\r' or code[rhs] == '\n')) : (rhs += 1) {}
        if (rhs + 1 >= semi or code[rhs] != '.' or code[rhs + 1] != '{') continue;
        const brace_close = findBalancedClose(code, rhs + 1, '{', '}') orelse continue;
        if (extractMslSourceFieldRange(code, rhs + 1, brace_close)) |mr| {
            if (!isProvenStaticMslExpr(raw_src, code, mr.start, mr.end, static_consts)) {
                std.debug.print(
                    "FAIL: address-keyed `getOrCompileBundle*` uses local bundle `{s}` with non-static `.msl_source` in {s}:{d}\n",
                    .{ ident, rel, lineNumberAt(raw_src, at) },
                );
                return RuntimeCompileAuditError.RuntimeSourceInBundleCompile;
            }
        }
    }
}

fn auditTestSourceForAddressKeyedCompile(allocator: std.mem.Allocator, rel: []const u8, src: []const u8) !void {
    var static_consts = try collectTopLevelStaticStringConsts(allocator, src);
    defer static_consts.deinit();

    const code = try stripZigCommentsAndStrings(allocator, src);
    defer allocator.free(code);

    // Rule 1: Zero direct `.getOrCompileStatic(` / `.getOrCompileStaticFc(` calls in `tests/`.
    for ([_][]const u8{ ".getOrCompileStatic(", ".getOrCompileStaticFc(" }) |needle| {
        if (std.mem.indexOf(u8, code, needle)) |at| {
            std.debug.print(
                "FAIL: `{s}` forbidden in {s}:{d} (use `harness.compileRuntimeMsl*` for runtime/mutated MSL or `getOrCompileBundle` for static bundles)\n",
                .{ needle, rel, lineNumberAt(src, at) },
            );
            return RuntimeCompileAuditError.StaticCompileInTests;
        }
    }

    // Rule 2: Every `.getOrCompileBundle(` / `.getOrCompileBundleFc(` call in `tests/` must pass
    // a static bundle (either a named static bundle or an inline `.{ .msl_source = <static> }`).
    for ([_][]const u8{ ".getOrCompileBundle(", ".getOrCompileBundleFc(" }) |needle| {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, code, pos, needle)) |at| {
            const open_paren = at + needle.len - 1;
            pos = open_paren + 1;
            const close_paren = findBalancedClose(code, open_paren, '(', ')') orelse continue;

            // Find the 2nd top-level argument (`bundle`) inside `(...)`.
            var p = open_paren + 1;
            var depth: usize = 0;
            var arg2_start: ?usize = null;
            var arg2_end: usize = close_paren;
            while (p < close_paren) : (p += 1) {
                const ch = code[p];
                if (ch == '(' or ch == '{' or ch == '[') {
                    depth += 1;
                } else if (ch == ')' or ch == '}' or ch == ']') {
                    if (depth > 0) depth -= 1;
                } else if (ch == ',' and depth == 0) {
                    if (arg2_start == null) {
                        arg2_start = p + 1;
                    } else {
                        arg2_end = p;
                        break;
                    }
                }
            }
            const a2s = arg2_start orelse continue;
            var s = a2s;
            while (s < arg2_end and (code[s] == ' ' or code[s] == '\t' or code[s] == '\r' or code[s] == '\n')) : (s += 1) {}
            var e = arg2_end;
            while (e > s and (code[e - 1] == ' ' or code[e - 1] == '\t' or code[e - 1] == '\r' or code[e - 1] == '\n')) : (e -= 1) {}
            if (s >= e) continue;

            if (e - s >= 2 and code[s] == '.' and code[s + 1] == '{') {
                const brace_close = findBalancedClose(code, s + 1, '{', '}') orelse continue;
                if (extractMslSourceFieldRange(code, s + 1, brace_close)) |mr| {
                    if (!isProvenStaticMslExpr(src, code, mr.start, mr.end, &static_consts)) {
                        std.debug.print(
                            "FAIL: address-keyed `{s}` with non-static `.msl_source = {s}` in {s}:{d} (use `harness.compileRuntimeMsl*`)\n",
                            .{ needle, std.mem.trim(u8, src[mr.start..mr.end], " \t\r\n"), rel, lineNumberAt(src, at) },
                        );
                        return RuntimeCompileAuditError.RuntimeSourceInBundleCompile;
                    }
                }
            } else {
                // Plain identifier argument: verify it wasn't locally initialized with a non-static `.msl_source`.
                const arg_txt = code[s..e];
                var all_ident = true;
                for (arg_txt) |c| {
                    if (!isAuditIdentChar(c)) {
                        all_ident = false;
                        break;
                    }
                }
                if (all_ident) {
                    try checkLocalBundleInitStatic(src, code, at, arg_txt, &static_consts, rel);
                }
            }
        }
    }
}

test "harness: audit tests/**/*.zig forbid getOrCompileStatic* and runtime-source getOrCompileBundle*" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var dir = try cwd.openDir(io, "tests", .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(allocator);
    defer walker.deinit();

    var checked: usize = 0;
    while (try walker.next(io)) |ent| {
        if (ent.kind != .file) continue;
        if (!std.mem.endsWith(u8, ent.path, ".zig")) continue;
        const rel = try std.fmt.allocPrint(allocator, "tests/{s}", .{ent.path});
        defer allocator.free(rel);
        const src = try cwd.readFileAlloc(io, rel, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(src);
        checked += 1;
        try auditTestSourceForAddressKeyedCompile(allocator, rel, src);
    }
    try std.testing.expect(checked >= 25);
}

test "harness: audit self-tests catch getOrCompileStatic* and runtime-source getOrCompileBundle* patterns" {
    const allocator = std.testing.allocator;

    // 1. Direct getOrCompileStatic / getOrCompileStaticFc in tests/ is forbidden.
    try std.testing.expectError(
        RuntimeCompileAuditError.StaticCompileInTests,
        auditTestSourceForAddressKeyedCompile(allocator, "tests/fake.zig",
            \\fn bad(ctx: *qs.Context, src: []const u8) !qs.Pipeline {
            \\    return ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, src, "k", .mlx_safe);
            \\}
        ),
    );
    try std.testing.expectError(
        RuntimeCompileAuditError.StaticCompileInTests,
        auditTestSourceForAddressKeyedCompile(allocator, "tests/fake.zig",
            \\fn bad(ctx: *qs.Context, src: []const u8, fc: *const qs.FnConstants) !qs.Pipeline {
            \\    return ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, src, "k", .mlx_safe, fc);
            \\}
        ),
    );

    // 2. Inline getOrCompileBundle / getOrCompileBundleFc with heap/runtime `.msl_source` is forbidden.
    try std.testing.expectError(
        RuntimeCompileAuditError.RuntimeSourceInBundleCompile,
        auditTestSourceForAddressKeyedCompile(allocator, "tests/fake.zig",
            \\fn bad(ctx: *qs.Context, mut_msl: []const u8) !qs.Pipeline {
            \\    return ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "k", .msl_source = mut_msl, .math_mode = .fast });
            \\}
        ),
    );
    try std.testing.expectError(
        RuntimeCompileAuditError.RuntimeSourceInBundleCompile,
        auditTestSourceForAddressKeyedCompile(allocator, "tests/fake.zig",
            \\fn bad(ctx: *qs.Context, gen: anytype) !qs.Pipeline {
            \\    return ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = gen.fn_name_z, .msl_source = gen.source, .math_mode = .mlx_safe });
            \\}
        ),
    );
    try std.testing.expectError(
        RuntimeCompileAuditError.RuntimeSourceInBundleCompile,
        auditTestSourceForAddressKeyedCompile(allocator, "tests/fake.zig",
            \\fn bad(ctx: *qs.Context, patched: []const u8, fc: *const qs.FnConstants) !qs.Pipeline {
            \\    return ctx.pipelines.getOrCompileBundleFc(ctx.dev, .{ .fn_name_z = "k", .msl_source = patched, .math_mode = .fast }, fc);
            \\}
        ),
    );

    // 3. Local bundle variable built from heap `.msl_source` and passed to getOrCompileBundle is forbidden.
    try std.testing.expectError(
        RuntimeCompileAuditError.RuntimeSourceInBundleCompile,
        auditTestSourceForAddressKeyedCompile(allocator, "tests/fake.zig",
            \\fn bad(ctx: *qs.Context, mut_src: []const u8) !qs.Pipeline {
            \\    const b: qs.KernelBundle = .{ .fn_name_z = "k", .msl_source = mut_src, .math_mode = .fast };
            \\    return ctx.pipelines.getOrCompileBundle(ctx.dev, b);
            \\}
        ),
    );

    // 4. Positive: proven static bundles and `harness.compileRuntimeMsl*` pass cleanly.
    try auditTestSourceForAddressKeyedCompile(allocator, "tests/good.zig",
        \\const V1Hdr = @embedFile("hdr.h");
        \\const V1StaticMsl = V1Hdr ++
        \\    \\kernel void k() {}
        \\;
        \\fn good(ctx: *qs.Context, mut_src: []const u8, gen: anytype) !void {
        \\    _ = try harness.compileRuntimeMsl(ctx, mut_src, "k", .fast);
        \\    _ = try harness.compileRuntimeMsl(ctx, gen.source, gen.fn_name_z, .mlx_safe);
        \\    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, dflash2.edges_probs_bundle);
        \\    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "k", .msl_source = fusion_gen.k_msl, .math_mode = .mlx_safe });
        \\    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "k", .msl_source = harness.QSRV_UNPACK_MSL, .math_mode = .fast });
        \\    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "k", .msl_source = catalog.metal_units.get(.k).source, .math_mode = .mlx_stock });
        \\    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "k", .msl_source = comptime op.msl(), .math_mode = .fast });
        \\    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{ .fn_name_z = "k", .msl_source = V1StaticMsl, .math_mode = .mlx_safe });
        \\}
    );
}
