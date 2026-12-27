// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, f64 CPU Oracle, Compiled GPU Mutants, and Paired A/B/B/A Speed Gate
//! for TurboNAX v2 Package C (`turbonax_gemm_gather`):
//!   1. `narrow` (`NarrowGemmN32Core`): 32-column BF16 NAX GEMM (`L in {1, 16, 37, 64, 300}`,
//!      `K in {256, 1024, 5120}`, `out in {bf16, f16, f32}`) — 0-ULP vs v1 `gemm_n32.metal` + f64 oracle.
//!   2. `mlx_gemm` (`MlxGemmNtCore`): MLX-exact NAX NT GEMM covering all 5 v1 `mlx_gemm_f64.zig` shapes
//!      plus all 26/26 `(TA, TB, mma) x {single, KBLK}` graphs — 0-ULP vs v1 `mlx_gemm_{loop,nt}.metal`
//!      using verbatim kit MLX steel headers (`defines.h`, `type_traits.h`, `integral_constant.h`, `nax.h`)
//!      + f64 oracle.
//!   3. `decoded_gather` (`DecodedGatherCore` & `DecodedGatherGuCore`): `E=6, N=256, K=256`,
//!      `counts={70,0,9,130,1,64}` (`P=274`) plain & paired GU (`lim=0, 0.5`), `bf16` & `f16` —
//!      0-ULP vs v1 `gather_nax{,_gu}.metal` + f64 oracle on both plain and GU paths.
//!   4. `gather_qmm` (`GatherQmmTileScanCore`, `GatherQmmSegDbCore`, `GatherQmmStagedCore`):
//!      - Tile scan across ragged runs & empty experts (`bm in {16, 32, 64, 96, 128, 256}`) —
//!        0-ULP vs v1 `gather_qmm_nax_scan.metal`.
//!      - `SegDb`: affine `2/3/4/8-bit` (`G in {32, 64, 128}`), `MXFP4` (`G=32`, all 16 e2m1 + 256 e8m0 + NaN),
//!        `NVFP4` (`G=16`, all 16 e2m1 + 256 e4m3 including all 14 subnormals `0x01..0x07`/`0x81..0x87` + NaN in scales & x),
//!        aligned & unaligned (`N=96, K=160/192`), plain (`db32/db64/db96/seg64`) & row-mapped, paired separate & fused bank,
//!        SwiGLU (`limit=0, 1, 10`), weighted (`row_wt`), per-expert scales (`esc=1, 2, 3`), routed `moe_act` —
//!        0-ULP vs v1 `gather_qmm_nax{,_mapped}.metal` with verbatim kit `fp4_scale.metal` + f64 oracle.
//!      - `Staged`: all 16 unique register-staged/wide tiles x BOTH `MXFP4` & `NVFP4` (64/64 graphs),
//!        plain + token-order scatter (`k in {1, 2, 4, 6, 8}`) + paired routed, SwiGLU (`limit=0, 10`, `esc=2, 3`),
//!        weighted SwiGLU, `gx={0, 16, 32}` including `max_tiles > gx` wraparound —
//!        0-ULP vs v1 `gather_qmm_nax_staged.metal` (and v1 `mapped` for weighted) + f64 oracle.
//!   5. 24 compiled GPU mutants across all 4 sub-families + TileScan/SegDb/Staged/Scatter + NVFP4 e4m3 subnormal mutant.
//!   6. 13-row standard per-row speed gate vs verbatim v1 Metal via `harness.SpeedGate` (`-Dmicrobench=<dir>`).

const std = @import("std");
const qs = @import("quicksilver");
const qmlx = @import("quickmlx");
const gg = @import("turbonax_gemm_gather");
const nax_bf16 = @import("turbonax_nax_bf16");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

const v1_kit_digests_txt = @embedFile("v1_kit_digests_txt");
const v1_fp4_scale_metal = @embedFile("v1_fp4_scale_metal");
const v1_steel_defines_h = @embedFile("v1_steel_defines_h");
const v1_steel_type_traits_h = @embedFile("v1_steel_type_traits_h");
const v1_steel_integral_constant_h = @embedFile("v1_steel_integral_constant_h");
const v1_steel_nax_h = @embedFile("v1_steel_nax_h");

const v1_mpp_metal = @embedFile("v1_mpp_metal");
// v1's kernel texts, kept unchanged as the bit reference (`ref/v1/ORIGIN.txt`, `v1_reference_test.zig`).
const v1_gemm_n32_metal = @embedFile("ref/v1/narrow/gemm_n32.metal");
const v1_mlx_gemm_loop_metal = @embedFile("ref/v1/mlx_gemm/mlx_gemm_loop.metal");
const v1_mlx_gemm_nt_metal = @embedFile("ref/v1/mlx_gemm/mlx_gemm_nt.metal");
const v1_gather_nax_metal = @embedFile("ref/v1/decoded_gather/gather_nax.metal");
const v1_gather_nax_gu_metal = @embedFile("ref/v1/decoded_gather/gather_nax_gu.metal");
const v1_gqmm_hdr_metal = @embedFile("ref/v1/gather/gather_qmm_nax_header.metal");
const v1_gqmm_mapped_hdr_metal = @embedFile("ref/v1/gather/gather_qmm_nax_mapped_header.metal");
const v1_gqmm_staged_hdr_metal = @embedFile("ref/v1/gather/gather_qmm_nax_staged_header.metal");
const v1_gqmm_scan_metal = @embedFile("ref/v1/gather/gather_qmm_nax_scan.metal");
const v1_gqmm_plain_metal = @embedFile("ref/v1/gather/gather_qmm_nax.metal");
const v1_gqmm_mapped_metal = @embedFile("ref/v1/gather/gather_qmm_nax_mapped.metal");
const v1_gqmm_staged_metal = @embedFile("ref/v1/gather/gather_qmm_nax_staged.metal");

// Pinned mlx_serve_kit-26.11.4 SHA-256 digests for served v1 headers (fail-closed).
const PINNED_FP4_SCALE_SHA256 = "47b7312d892f23a05c0d5856f036c9dc34600225af96b58172b8fb88444180da";
const PINNED_STEEL_DEFINES_SHA256 = "b03cea6a7d5cfe814e6838d8536e2aacdcafd2744cb408e954fda336ce21759a";
const PINNED_STEEL_TYPE_TRAITS_SHA256 = "4766c5a3809d3cf7740e63acc5703ef76b6b4e85d8baf16602c9d517a2fd426c";
const PINNED_STEEL_INTEGRAL_CONSTANT_SHA256 = "748d04212ae45c82fe227355235d25422f8e24a52568d372f59da28a76244e56";
const PINNED_STEEL_NAX_SHA256 = "fb10bcae44095e9fed5c81213d03527dd5fe5ac11be11ec7784bd357c6f317ec";

fn checkSha256(bytes: []const u8, expected_hex: []const u8) !void {
    if (bytes.len == 0) return error.MissingV1KitHeaders;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const got_hex = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &got_hex, expected_hex)) return error.KitHeaderDigestMismatch;
}

fn verifyServedKitHeaders() !void {
    if (v1_fp4_scale_metal.len == 0 or v1_steel_nax_h.len == 0 or v1_kit_digests_txt.len == 0) {
        std.debug.print("[PKG-C] FAIL: served v1 kit headers missing; rebuild with `-Dsuite` or `-Dv1-kit=<dir>`\n", .{});
        return error.MissingV1KitHeaders;
    }
    try checkSha256(v1_fp4_scale_metal, PINNED_FP4_SCALE_SHA256);
    try checkSha256(v1_steel_defines_h, PINNED_STEEL_DEFINES_SHA256);
    try checkSha256(v1_steel_type_traits_h, PINNED_STEEL_TYPE_TRAITS_SHA256);
    try checkSha256(v1_steel_integral_constant_h, PINNED_STEEL_INTEGRAL_CONSTANT_SHA256);
    try checkSha256(v1_steel_nax_h, PINNED_STEEL_NAX_SHA256);
    // Cross-check fp4_scale.metal against the kit's own digests.txt.
    const want_line = PINNED_FP4_SCALE_SHA256 ++ "  kernels/common/fp4_scale.metal";
    if (std.mem.indexOf(u8, v1_kit_digests_txt, want_line) == null) return error.KitHeaderDigestMismatch;
}

fn buildV1MlxSteelHeader(allocator: std.mem.Allocator) ![]u8 {
    try verifyServedKitHeaders();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for ([_][]const u8{ v1_steel_defines_h, v1_steel_type_traits_h, v1_steel_integral_constant_h, v1_steel_nax_h }) |text| {
        var it = std.mem.splitScalar(u8, text, '\n');
        while (it.next()) |line| {
            if (std.mem.startsWith(u8, line, "#pragma once")) continue;
            if (std.mem.startsWith(u8, line, "#include \"mlx/")) continue;
            try out.appendSlice(allocator, line);
            try out.append(allocator, '\n');
        }
    }
    try out.appendSlice(allocator, "using namespace mlx::steel;\n");
    try out.appendSlice(allocator, v1_mlx_gemm_loop_metal);
    try out.append(allocator, '\n');
    return out.toOwnedSlice(allocator);
}

fn buildV1Fp4Header(allocator: std.mem.Allocator) ![]u8 {
    try verifyServedKitHeaders();
    return std.fmt.allocPrint(
        allocator,
        "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n{s}\n{s}\n",
        .{ v1_fp4_scale_metal, v1_gqmm_hdr_metal },
    );
}

// ── Shared Host Helpers & f64 Reference Decoders ──

fn f32ToBf16(x: f32) u16 {
    return harness.f32ToBf16Bits(x);
}

fn bf16ToF32(h: u16) f32 {
    return harness.bf16BitsToF32(h);
}

fn f32ToF16(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

fn f16ToF32(h: u16) f32 {
    const v: f16 = @bitCast(h);
    return @floatCast(v);
}

fn checkGuardTail(gt: harness.GuardedTensor) !void {
    switch (gt.dtype) {
        .bfloat16, .float16 => {
            const want: u16 = if (gt.is_v2) harness.SENTINEL_BF16_V2 else harness.SENTINEL_BF16_V1;
            for (gt.raw.hostSlice(u16).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        .float32 => {
            const want: u32 = if (gt.is_v2) harness.SENTINEL_F32_BITS_V2 else harness.SENTINEL_F32_BITS_V1;
            for (gt.raw.hostSlice(u32).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        .uint32 => {
            const want: u32 = if (gt.is_v2) harness.SENTINEL_U32_V2 else harness.SENTINEL_U32_V1;
            for (gt.raw.hostSlice(u32).?[gt.elems..]) |v| if (v != want) return error.GuardTailCorrupted;
        },
        else => return error.UnsupportedDType,
    }
}

fn e2m1F64(c: u32) f64 {
    const mag = [8]f64{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const v = mag[c & 7];
    return if ((c & 8) != 0) -v else v;
}

fn e8m0F64(b: u8) f64 {
    if (b == 0xff) return std.math.nan(f64);
    return std.math.ldexp(@as(f64, 1.0), @as(i32, b) - 127);
}

fn e4m3F64(b: u8) f64 {
    const e: i32 = (b >> 3) & 0xf;
    const m: f64 = @floatFromInt(b & 7);
    if (e == 15 and (b & 7) == 7) return std.math.nan(f64);
    const v = if (e == 0) m / 8.0 * std.math.ldexp(@as(f64, 1.0), -6) else (1.0 + m / 8.0) * std.math.ldexp(@as(f64, 1.0), e - 7);
    return if ((b & 0x80) != 0) -v else v;
}

fn siluF64(g: f64) f64 {
    return g / (1.0 + @exp(-g));
}

/// Builds the served 65,536-entry MLX Metal `Sigmoid<bfloat>` table via TurboNAX's single owner.
fn fillSigmoidTableBf16(dst: []u16) void {
    std.debug.assert(dst.len == nax_bf16.sigtab_gates.SIGTAB_LEN);
    nax_bf16.sigtab_gates.buildSigtabHostBf16(dst[0..nax_bf16.sigtab_gates.SIGTAB_LEN]);
}

/// Independent f64 dequantize-and-dot oracle for one `(row, col)` of `gather_qmm` (affine 2/3/4/8-bit, MXFP4, NVFP4).
fn gatherQmmDotF64(
    fmt: gg.gather_qmm.QuantFormatSpec,
    x_row: []const u16,
    w_row_u32: []const u32,
    sc_u8: ?[]const u8,
    sc_bf16: ?[]const u16,
    bi_bf16: ?[]const u16,
    k_dim: u32,
) struct { sum: f64, mag: f64, has_nan: bool } {
    var sum: f64 = 0.0;
    var mag: f64 = 0.0;
    var has_nan = false;
    const bytes = std.mem.sliceAsBytes(w_row_u32);
    for (0..k_dim) |kk| {
        const xv: f64 = bf16ToF32(x_row[kk]);
        const gi = kk / fmt.group;
        var wv: f64 = 0.0;
        if (fmt.mx) {
            const nib: u32 = (w_row_u32[kk / 8] >> @intCast((kk % 8) * 4)) & 0xf;
            const sc = if (fmt.group == 16) e4m3F64(sc_u8.?[gi]) else e8m0F64(sc_u8.?[gi]);
            wv = e2m1F64(nib) * sc;
        } else {
            const q_val: u32 = switch (fmt.bits) {
                2 => (w_row_u32[kk / 16] >> @intCast((kk % 16) * 2)) & 0x3,
                4 => (w_row_u32[kk / 8] >> @intCast((kk % 8) * 4)) & 0xf,
                8 => bytes[kk],
                3 => blk: {
                    const bit_pos = kk * 3;
                    const b0: u32 = bytes[bit_pos / 8];
                    const b1: u32 = if (bit_pos / 8 + 1 < bytes.len) bytes[bit_pos / 8 + 1] else 0;
                    break :blk ((b0 | (b1 << 8)) >> @intCast(bit_pos % 8)) & 0x7;
                },
                else => unreachable,
            };
            const s: f64 = bf16ToF32(sc_bf16.?[gi]);
            const b: f64 = bf16ToF32(bi_bf16.?[gi]);
            wv = @as(f64, @floatFromInt(q_val)) * s + b;
        }
        const prod = xv * wv;
        if (std.math.isNan(prod)) {
            has_nan = true;
        } else {
            sum += prod;
            mag += @abs(prod);
        }
    }
    return .{ .sum = sum, .mag = mag, .has_nan = has_nan };
}

/// Bit-exact `v1 == v2` comparison treating NaN bit-patterns identically (`0-ULP`).
fn expectExactU16(v1: []const u16, v2: []const u16, label: []const u8) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            std.debug.print("[PKG-C 0-ULP FAIL] {s} idx={d}: v1=0x{x:0>4} ({d:.6}) vs v2=0x{x:0>4} ({d:.6})\n", .{
                label, i, a, bf16ToF32(a), b, bf16ToF32(b),
            });
            return error.ParityMismatch;
        }
    }
}

fn expectExactU32(v1: []const u32, v2: []const u32, label: []const u8) !void {
    try std.testing.expectEqual(v1.len, v2.len);
    for (v1, v2, 0..) |a, b, i| {
        if (a != b) {
            const fa: f32 = @bitCast(a);
            const fb: f32 = @bitCast(b);
            std.debug.print("[PKG-C 0-ULP FAIL] {s} idx={d}: v1=0x{x:0>8} ({d:.6}) vs v2=0x{x:0>8} ({d:.6})\n", .{
                label, i, a, fa, b, fb,
            });
            return error.ParityMismatch;
        }
    }
}

// ── Verbatim v1 Metal Compilation Helpers (via `qmlx.custom_kernel.generateSource`) ──

const V1Compiled = struct {
    gen: qmlx.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    desc: qmlx.custom_kernel.KernelDesc,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    targs: []const qmlx.custom_kernel.TemplateBinding,
) !V1Compiled {
    var gen = try qmlx.custom_kernel.generateSource(allocator, desc, ins, outs, targs);
    errdefer gen.deinit(allocator);
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = gen.fn_name_z,
        .msl_source = gen.source,
        .math_mode = desc.math_mode,
    });
    return .{ .gen = gen, .pso = pso };
}

fn encodeV1(
    ctx: *qs.Context,
    enc: *qs.Encoder,
    v1: *const V1Compiled,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    grid_tg: [3]u32,
    tg: [3]u32,
) !void {
    const grid_threads: [3]u32 = .{ grid_tg[0] * tg[0], grid_tg[1] * tg[1], grid_tg[2] * tg[2] };
    try qmlx.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, v1.pso, v1.gen.shape_infos, ins, outs, grid_threads, tg, null);
}

const V1_DECODED_HEADER =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\template <typename T>
    \\struct GgRow {
    \\    threadgroup T *row;
    \\    void emit(uint i, float4 v) { *(threadgroup vec<T, 4> *)(row + 4 * i) = vec<T, 4>(v); }
    \\};
    \\constexpr constant uint UNIT = 32;
    \\constexpr constant uint UPB = 1;
    \\#define DEQ_AT(w, row, blk, u, o) { \
    \\    const device half *p_ = (const device half *)((w) + size_t(row) * ROWB) + size_t(blk) * UNIT; \
    \\    for (uint i_ = 0; i_ < 8; i_++) (o).emit(i_, float4(p_[4 * i_], p_[4 * i_ + 1], p_[4 * i_ + 2], p_[4 * i_ + 3])); }
    \\
;
const V1_DECODED_BUF = "threadgroup float buf[128 * (2 * UNIT + 8) / 2];\n";

// ============================================================================
// 1. Sub-family 1: `narrow` (`NarrowGemmN32Core`) — 0-ULP vs v1 + f64 oracle
// ============================================================================

test "gpu-pkg-c-parity: 1/5 narrow gemmN32 0-ULP vs v1 + f64 oracle across L={1,16,37,64,300}, K={256,1024,5120}, out={bf16,f16,f32}" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const shapes = [_]struct { l: u32, k: u32 }{
        .{ .l = 1, .k = 256 },
        .{ .l = 16, .k = 256 },
        .{ .l = 37, .k = 1024 },
        .{ .l = 64, .k = 5120 },
        .{ .l = 300, .k = 5120 },
    };
    const out_dtypes = [_]qs.DType{ .bfloat16, .float16, .float32 };

    for (shapes) |sh| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const x = try arena.allocTensor(&.{ @intCast(sh.l), @intCast(sh.k) }, .bfloat16);
        const w = try arena.allocTensor(&.{ 32, @intCast(sh.k) }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xC101 +% sh.l +% sh.k, 0.5);
        harness.fillDeterministicBf16(w.hostSlice(u16).?, 0xC102 +% sh.l +% sh.k, 0.25);

        for (out_dtypes) |dt| {
            const y1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(sh.l), 32 }, dt, false);
            const y2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(sh.l), 32 }, dt, true);

            const ins = [_]qs.Tensor{ x, w };
            const outs = [_]qs.Tensor{y1.view};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "OT", .value = .{ .dtype = dt } },
                .{ .name = "KD", .value = .{ .int = @intCast(sh.k) } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_gemm_n32_v1",
                .input_names = &.{ "x", "w" },
                .output_names = &.{"y"},
                .source = v1_gemm_n32_metal,
                .header = v1_mpp_metal,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ 1, (sh.l + 15) / 16, 1 }, .{ 256, 1, 1 });
            _ = try gg.encodeNarrowGemmN32(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .w = w, .y = y2.view });
            enc.end();
            _ = try cb.commitAndWait();

            try checkGuardTail(y1);
            try checkGuardTail(y2);
            switch (dt) {
                .bfloat16, .float16 => try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "narrow"),
                .float32 => try expectExactU32(y1.view.hostSlice(u32).?, y2.view.hostSlice(u32).?, "narrow"),
                else => unreachable,
            }

            // Independent f64 oracle check on sample rows (first, middle, last).
            const xs = x.hostSlice(u16).?;
            const ws = w.hostSlice(u16).?;
            const check_rows = [_]u32{ 0, sh.l / 2, sh.l - 1 };
            for (check_rows) |row| {
                for (0..32) |col| {
                    var acc: f64 = 0.0;
                    var mag: f64 = 0.0;
                    for (0..sh.k) |kk| {
                        const p = @as(f64, bf16ToF32(xs[row * sh.k + kk])) * @as(f64, bf16ToF32(ws[col * sh.k + kk]));
                        acc += p;
                        mag += @abs(p);
                    }
                    const got: f64 = switch (dt) {
                        .bfloat16 => bf16ToF32(y2.view.hostSlice(u16).?[row * 32 + col]),
                        .float16 => f16ToF32(y2.view.hostSlice(u16).?[row * 32 + col]),
                        .float32 => y2.view.hostSlice(f32).?[row * 32 + col],
                        else => unreachable,
                    };
                    const tol: f64 = switch (dt) {
                        .bfloat16 => 1.0 / 256.0 * @abs(acc) + 1e-4 * mag + 1e-6,
                        .float16 => 1.0 / 1024.0 * @abs(acc) + 1e-4 * mag + 1e-5,
                        .float32 => 1e-4 * mag + 1e-5,
                        else => unreachable,
                    };
                    try std.testing.expect(@abs(got - acc) <= tol);
                }
            }
        }
    }
    std.debug.print("[PKG-C] 1/5 narrow gemmN32 (15 shape x dtype cases) 0-ULP vs v1 + f64 oracle: PASS\n", .{});
}

// ============================================================================
// 2. Sub-family 2: `mlx_gemm` (`MlxGemmNtCore`) — 0-ULP vs v1 + f64 oracle
// ============================================================================

test "gpu-pkg-c-parity: 2/5 mlx_gemm NT 0-ULP vs v1 + f64 oracle across DeepSeek-V4.1 router, wo_a, mixed & unaligned" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const v1_hdr = try buildV1MlxSteelHeader(allocator);
    defer allocator.free(v1_hdr);

    const Case = struct {
        name: []const u8,
        m: u32,
        n: u32,
        k: u32,
        ta: qs.DType,
        tb: qs.DType,
        mma: qs.DType,
        out_r: qs.DType,
        blocked: bool,
    };
    const cases = [_]Case{
        // All 5 exact v1 `mlx_gemm_f64.zig:121-125` shapes (DeepSeek-V4.1 router & wo_a)
        .{ .name = "v1_router_40_f32_single", .m = 40, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "v1_router_200_bf16_f32_single", .m = 200, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .float32, .blocked = false },
        .{ .name = "v1_router_200_bf16_f32_blk", .m = 200, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .float32, .blocked = true },
        .{ .name = "v1_woa_128_bf16_bf16_single", .m = 128, .n = 1024, .k = 4096, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = false },
        .{ .name = "v1_woa_100_bf16_f32_blk", .m = 100, .n = 1024, .k = 4096, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .float32, .blocked = true },
        // Additional DeepSeek-V4.1 blocked f32 & out_r=f16
        .{ .name = "dsv41_router_200_f32_blk", .m = 200, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "dsv41_woa_128_f16_out", .m = 128, .n = 1024, .k = 4096, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float16, .blocked = true },
        // All remaining (TA, TB, mma) x {single, blk} graphs (26/26 total coverage)
        .{ .name = "f16_f16_mma_f16_single", .m = 19, .n = 67, .k = 96, .ta = .float16, .tb = .float16, .mma = .float16, .out_r = .float16, .blocked = false },
        .{ .name = "f16_f16_mma_f16_blk", .m = 37, .n = 96, .k = 288, .ta = .float16, .tb = .float16, .mma = .float16, .out_r = .float16, .blocked = true },
        .{ .name = "f16_f16_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .float16, .tb = .float16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "f16_f16_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .float16, .tb = .float16, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "f32_f32_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .float32, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "f32_f32_mma_f32_blk", .m = 65, .n = 129, .k = 288, .ta = .float32, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "bf16_f32_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .bfloat16, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "bf16_f32_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .bfloat16, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "f32_bf16_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .float32, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "f32_bf16_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .float32, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "bf16_f32_mma_bf16_single", .m = 37, .n = 96, .k = 160, .ta = .bfloat16, .tb = .float32, .mma = .bfloat16, .out_r = .bfloat16, .blocked = false },
        .{ .name = "bf16_f32_mma_bf16_blk", .m = 37, .n = 96, .k = 288, .ta = .bfloat16, .tb = .float32, .mma = .bfloat16, .out_r = .bfloat16, .blocked = true },
        .{ .name = "f32_bf16_mma_bf16_single", .m = 37, .n = 96, .k = 160, .ta = .float32, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = false },
        .{ .name = "f32_bf16_mma_bf16_blk", .m = 73, .n = 150, .k = 300, .ta = .float32, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = true },
        .{ .name = "f16_f32_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .float16, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "f16_f32_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .float16, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "f32_f16_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .float32, .tb = .float16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "f32_f16_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .float32, .tb = .float16, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "bf16_f16_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .bfloat16, .tb = .float16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "bf16_f16_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .bfloat16, .tb = .float16, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "f16_bf16_mma_f32_single", .m = 37, .n = 96, .k = 160, .ta = .float16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "f16_bf16_mma_f32_blk", .m = 37, .n = 96, .k = 288, .ta = .float16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = true },
        // Sub-fragment edge shapes (M < 16 and N < 16, single & KBLK)
        .{ .name = "subfrag_7x11_bf16_f32_single", .m = 7, .n = 11, .k = 256, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "subfrag_9x13_f32_blk", .m = 9, .n = 13, .k = 288, .ta = .float32, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = true },
    };

    for (cases, 0..) |c, ci| {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();
        const a = try arena.allocTensor(&.{ @intCast(c.m), @intCast(c.k) }, c.ta);
        const b = try arena.allocTensor(&.{ @intCast(c.n), @intCast(c.k) }, c.tb);
        const seed: u64 = 0xC200 +% ci;
        switch (c.ta) {
            .bfloat16 => harness.fillDeterministicBf16(a.hostSlice(u16).?, seed, 0.35),
            .float16 => for (a.hostSlice(u16).?, 0..) |*dst, i| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i *% 37 +% ci) % 251)) - 125)) * 0.004;
                dst.* = f32ToF16(v);
            },
            .float32 => harness.fillDeterministicF32(a.hostSlice(f32).?, seed, 0.35),
            else => unreachable,
        }
        switch (c.tb) {
            .bfloat16 => harness.fillDeterministicBf16(b.hostSlice(u16).?, seed +% 99, 0.25),
            .float16 => for (b.hostSlice(u16).?, 0..) |*dst, i| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i *% 53 +% ci) % 241)) - 120)) * 0.003;
                dst.* = f32ToF16(v);
            },
            .float32 => harness.fillDeterministicF32(b.hostSlice(f32).?, seed +% 99, 0.25),
            else => unreachable,
        }

        const y1 = try harness.allocGuardedTensor(&arena, &.{ @intCast(c.m), @intCast(c.n) }, .float32, false);
        const y2 = try harness.allocGuardedTensor(&arena, &.{ @intCast(c.m), @intCast(c.n) }, .float32, true);

        const ins = [_]qs.Tensor{ a, b };
        const outs = [_]qs.Tensor{y1.view};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = c.mma } },
            .{ .name = "TA", .value = .{ .dtype = c.ta } },
            .{ .name = "TB", .value = .{ .dtype = c.tb } },
            .{ .name = "OUT_R", .value = .{ .dtype = c.out_r } },
            .{ .name = "BM", .value = .{ .int = 64 } },
            .{ .name = "BN", .value = .{ .int = 128 } },
            .{ .name = "BK", .value = .{ .int = 256 } },
            .{ .name = "WM", .value = .{ .int = 2 } },
            .{ .name = "WN", .value = .{ .int = 4 } },
            .{ .name = "SWZ", .value = .{ .int = 1 } },
            .{ .name = "AM", .value = .{ .int = @intFromBool(c.m % 64 == 0) } },
            .{ .name = "AN", .value = .{ .int = @intFromBool(c.n % 128 == 0) } },
            .{ .name = "AK", .value = .{ .int = @intFromBool(c.k % 256 == 0) } },
            .{ .name = "KBLK", .value = .{ .int = @intFromBool(c.blocked) } },
        };
        var v1 = try compileV1(allocator, &ctx, .{
            .name = "tnx_mlx_gemm_nt_v1",
            .input_names = &.{ "a", "b" },
            .output_names = &.{"y"},
            .source = v1_mlx_gemm_nt_metal,
            .header = v1_hdr,
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        }, &ins, &outs, &targs);
        defer v1.deinit(allocator);

        const tiles_m = (c.m + 63) / 64;
        const tiles_n = (c.n + 127) / 128;
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ tiles_n * 2, (tiles_m + 1) / 2, 1 }, .{ 32, 4, 2 });
        _ = try gg.encodeMlxGemmNt(ctx.dev, &ctx.pipelines, &enc, .{
            .a = a,
            .b = b,
            .y = y2.view,
            .mma_dtype = c.mma,
            .out_round = c.out_r,
            .blocked = c.blocked,
        });
        enc.end();
        _ = try cb.commitAndWait();

        try checkGuardTail(y1);
        try checkGuardTail(y2);
        try expectExactU32(y1.view.hostSlice(u32).?, y2.view.hostSlice(u32).?, c.name);

        // f64 oracle spot check on boundary & interior cells.
        const ys = y2.view.hostSlice(f32).?;
        const sample_r = [_]u32{ 0, c.m / 2, c.m - 1 };
        const sample_c = [_]u32{ 0, c.n / 2, c.n - 1 };
        for (sample_r) |rr| {
            for (sample_c) |cc| {
                var acc: f64 = 0.0;
                var mag: f64 = 0.0;
                for (0..c.k) |kk| {
                    const av: f32 = switch (c.ta) {
                        .bfloat16 => bf16ToF32(a.hostSlice(u16).?[rr * c.k + kk]),
                        .float16 => f16ToF32(a.hostSlice(u16).?[rr * c.k + kk]),
                        .float32 => a.hostSlice(f32).?[rr * c.k + kk],
                        else => unreachable,
                    };
                    const bv: f32 = switch (c.tb) {
                        .bfloat16 => bf16ToF32(b.hostSlice(u16).?[cc * c.k + kk]),
                        .float16 => f16ToF32(b.hostSlice(u16).?[cc * c.k + kk]),
                        .float32 => b.hostSlice(f32).?[cc * c.k + kk],
                        else => unreachable,
                    };
                    const a_mma: f64 = switch (c.mma) {
                        .bfloat16 => bf16ToF32(f32ToBf16(av)),
                        .float16 => f16ToF32(f32ToF16(av)),
                        .float32 => av,
                        else => unreachable,
                    };
                    const b_mma: f64 = switch (c.mma) {
                        .bfloat16 => bf16ToF32(f32ToBf16(bv)),
                        .float16 => f16ToF32(f32ToF16(bv)),
                        .float32 => bv,
                        else => unreachable,
                    };
                    acc += a_mma * b_mma;
                    mag += @abs(a_mma * b_mma);
                }
                const rel_tol: f64 = if (c.out_r == .bfloat16) 1.0 / 256.0 else if (c.out_r == .float16) 1.0 / 1024.0 else 0.0;
                const tol: f64 = rel_tol * @abs(acc) + 1e-3 * mag + 1e-4;
                try std.testing.expect(@abs(@as(f64, ys[rr * c.n + cc]) - acc) <= tol);
            }
        }
    }
    std.debug.print("[PKG-C] 2/5 mlx_gemm NT ({d} shapes/dtypes/KBLK cases) 0-ULP vs v1 + f64 oracle: PASS\n", .{cases.len});
}

// ============================================================================
// 3. Sub-family 3: `decoded_gather` (`DecodedGather{,Gu}Core`) — 0-ULP vs v1 + f64
// ============================================================================

test "gpu-pkg-c-parity: 3/5 decoded_gather plain & GU 0-ULP vs v1 + f64 oracle (bf16 & f16, lim=0 & 0.5)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const E: u32 = 6;
    const N: u32 = 256;
    const K: u32 = 256;
    const counts = [E]u32{ 70, 0, 9, 130, 1, 64 };
    const P: u32 = 70 + 0 + 9 + 130 + 1 + 64;

    var offs_h: [E + 1]i32 = undefined;
    var tiles_h: [E + 1]i32 = undefined;
    var ids_h: [P]u32 = undefined;
    var at: u32 = 0;
    var tile: i32 = 0;
    for (counts, 0..) |c, e| {
        offs_h[e] = @intCast(at);
        tiles_h[e] = tile;
        for (0..c) |_| {
            ids_h[at] = @intCast(e);
            at += 1;
        }
        tile += @intCast((c + 63) / 64);
    }
    offs_h[E] = @intCast(at);
    tiles_h[E] = tile;

    const v1_plain_src = V1_DECODED_BUF ++ v1_gather_nax_metal;
    const v1_gu_src = V1_DECODED_BUF ++ v1_gather_nax_gu_metal;

    for ([_]qs.DType{ .bfloat16, .float16 }) |dt| {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ P, K }, dt);
        const wg = try arena.allocTensor(&.{ E, N, 2 * K }, .uint8);
        const wu = try arena.allocTensor(&.{ E, N, 2 * K }, .uint8);
        const offs = try arena.allocTensor(&.{E + 1}, .int32);
        const tiles = try arena.allocTensor(&.{E + 1}, .int32);
        const wts = try arena.allocTensor(&.{P}, .float32);
        const lim = try arena.allocTensor(&.{1}, .float32);
        @memcpy(offs.hostSlice(i32).?, &offs_h);
        @memcpy(tiles.hostSlice(i32).?, &tiles_h);
        harness.fillDeterministicF32(wts.hostSlice(f32).?, 0xC301, 0.8);

        var rng = std.Random.DefaultPrng.init(0xC302);
        const rnd = rng.random();
        for (x.hostSlice(u16).?) |*v| {
            const fv: f32 = @floatCast(rnd.floatNorm(f64) * 0.5);
            v.* = if (dt == .bfloat16) f32ToBf16(fv) else f32ToF16(fv);
        }
        for ([_]qs.Tensor{ wg, wu }) |bank| {
            const h_slice: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bank.hostSlice(u8).?));
            for (h_slice) |*v| {
                const fv: f32 = @floatCast(rnd.floatNorm(f64) * 0.05);
                v.* = f32ToF16(bf16ToF32(f32ToBf16(fv)));
            }
        }

        const groups: u32 = (P + 63) / 64 + E;

        // Plain decoded_gather
        {
            const o1 = try harness.allocGuardedTensor(&arena, &.{ P, N }, dt, false);
            const o2 = try harness.allocGuardedTensor(&arena, &.{ P, N }, dt, true);
            const ins = [_]qs.Tensor{ x, wg, offs, tiles };
            const outs = [_]qs.Tensor{o1.view};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = dt } },
                .{ .name = "K", .value = .{ .int = K } },
                .{ .name = "N", .value = .{ .int = N } },
                .{ .name = "E", .value = .{ .int = E } },
                .{ .name = "ROWB", .value = .{ .int = 2 * K } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_v1_decoded_gather",
                .input_names = &.{ "x", "w", "offs", "tiles" },
                .output_names = &.{"out"},
                .source = v1_plain_src,
                .header = V1_DECODED_HEADER,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ N / 128, groups, 1 }, .{ 128, 1, 1 });
            _ = try gg.encodeDecodedGather(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x,
                .w = wg,
                .offs = offs,
                .tiles = tiles,
                .out = o2.view,
                .groups = groups,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try checkGuardTail(o1);
            try checkGuardTail(o2);
            try expectExactU16(o1.view.hostSlice(u16).?, o2.view.hostSlice(u16).?, "decoded_gather_plain");

            // Independent f64 oracle check on plain decoded_gather sample cells.
            const wg_h: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, wg.hostSlice(u8).?));
            const xs = x.hostSlice(u16).?;
            const ys = o2.view.hostSlice(u16).?;
            for ([_]u32{ 0, 70, 79, 209, 210, P - 1 }) |r| {
                const e = ids_h[r];
                for ([_]u32{ 0, 31, 127, 255 }) |c| {
                    var acc: f64 = 0.0;
                    var mag: f64 = 0.0;
                    for (0..K) |kk| {
                        const xv: f64 = if (dt == .bfloat16) bf16ToF32(xs[r * K + kk]) else f16ToF32(xs[r * K + kk]);
                        const wv: f64 = f16ToF32(wg_h[(e * N + c) * K + kk]);
                        acc += xv * wv;
                        mag += @abs(xv * wv);
                    }
                    const got: f64 = if (dt == .bfloat16) bf16ToF32(ys[r * N + c]) else f16ToF32(ys[r * N + c]);
                    const tol = 1.0 / 64.0 * @abs(acc) + 2e-3 * mag + 1e-3;
                    try std.testing.expect(@abs(got - acc) <= tol);
                }
            }
        }

        // Paired GU decoded_gather (lim = 0.0 and lim = 0.5)
        for ([_]f32{ 0.0, 0.5 }) |lim_val| {
            lim.hostSlice(f32).?[0] = lim_val;
            const o1 = try harness.allocGuardedTensor(&arena, &.{ P, N }, dt, false);
            const o2 = try harness.allocGuardedTensor(&arena, &.{ P, N }, dt, true);
            const ins = [_]qs.Tensor{ x, wg, wu, offs, tiles, wts, lim };
            const outs = [_]qs.Tensor{o1.view};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = dt } },
                .{ .name = "K", .value = .{ .int = K } },
                .{ .name = "N", .value = .{ .int = N } },
                .{ .name = "E", .value = .{ .int = E } },
                .{ .name = "ROWB", .value = .{ .int = 2 * K } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_v1_decoded_gather_gu",
                .input_names = &.{ "x", "wg", "wu", "offs", "tiles", "wts", "lim" },
                .output_names = &.{"out"},
                .source = v1_gu_src,
                .header = V1_DECODED_HEADER,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ N / 64, groups, 1 }, .{ 128, 1, 1 });
            _ = try gg.encodeDecodedGatherGu(ctx.dev, &ctx.pipelines, &enc, .{
                .x = x,
                .wg = wg,
                .wu = wu,
                .offs = offs,
                .tiles = tiles,
                .wts = wts,
                .lim = lim,
                .out = o2.view,
                .groups = groups,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try checkGuardTail(o1);
            try checkGuardTail(o2);
            try expectExactU16(o1.view.hostSlice(u16).?, o2.view.hostSlice(u16).?, "decoded_gather_gu");

            // f64 oracle check on sample cells.
            const wg_h: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, wg.hostSlice(u8).?));
            const wu_h: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, wu.hostSlice(u8).?));
            const xs = x.hostSlice(u16).?;
            const wt_s = wts.hostSlice(f32).?;
            const ys = o2.view.hostSlice(u16).?;
            for ([_]u32{ 0, 70, 79, 209, 210, P - 1 }) |r| {
                const e = ids_h[r];
                for ([_]u32{ 0, 31, 127, 255 }) |c| {
                    var g_acc: f64 = 0;
                    var u_acc: f64 = 0;
                    var g_mag: f64 = 0;
                    var u_mag: f64 = 0;
                    for (0..K) |kk| {
                        const xv: f64 = if (dt == .bfloat16) bf16ToF32(xs[r * K + kk]) else f16ToF32(xs[r * K + kk]);
                        const gv: f64 = f16ToF32(wg_h[(e * N + c) * K + kk]);
                        const uv: f64 = f16ToF32(wu_h[(e * N + c) * K + kk]);
                        g_acc += xv * gv;
                        g_mag += @abs(xv * gv);
                        u_acc += xv * uv;
                        u_mag += @abs(xv * uv);
                    }
                    var g = g_acc;
                    var u = u_acc;
                    if (lim_val > 0.0) {
                        g = @min(g, @as(f64, lim_val));
                        u = std.math.clamp(u, -@as(f64, lim_val), @as(f64, lim_val));
                    }
                    const ref = siluF64(g) * u * @as(f64, wt_s[r]);
                    const got: f64 = if (dt == .bfloat16) bf16ToF32(ys[r * N + c]) else f16ToF32(ys[r * N + c]);
                    const tol = 1.0 / 64.0 * @abs(ref) + 2e-3 * (g_mag * @abs(u) + u_mag * @abs(g)) * @abs(@as(f64, wt_s[r])) + 1e-3;
                    try std.testing.expect(@abs(got - ref) <= tol);
                }
            }
        }
    }
    // Single-expert (`E=1`) edge case for both decoded_gather plain and GU (verifies binary search with lo == hi == 0).
    {
        var e1_arena = try ctx.createArena(16 * 1024 * 1024);
        defer e1_arena.deinit();
        const E1: u32 = 1;
        const P1: u32 = 70;
        const x1 = try e1_arena.allocTensor(&.{ P1, K }, .bfloat16);
        const wg1 = try e1_arena.allocTensor(&.{ E1, N, 2 * K }, .uint8);
        const wu1 = try e1_arena.allocTensor(&.{ E1, N, 2 * K }, .uint8);
        const offs1 = try e1_arena.allocTensor(&.{E1 + 1}, .int32);
        const tiles1 = try e1_arena.allocTensor(&.{E1 + 1}, .int32);
        const wts1 = try e1_arena.allocTensor(&.{P1}, .float32);
        const lim1 = try e1_arena.allocTensor(&.{1}, .float32);
        harness.fillDeterministicBf16(x1.hostSlice(u16).?, 0xC3E1, 0.45);
        harness.fillDeterministicF32(wts1.hostSlice(f32).?, 0xC3E2, 0.8);
        lim1.hostSlice(f32).?[0] = 0.5;
        offs1.hostSlice(i32).?[0] = 0;
        offs1.hostSlice(i32).?[1] = @intCast(P1);
        tiles1.hostSlice(i32).?[0] = 0;
        tiles1.hostSlice(i32).?[1] = 2; // ceil(70/64) = 2
        for ([_]qs.Tensor{ wg1, wu1 }, 0..) |bank, bi| {
            const hs: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bank.hostSlice(u8).?));
            for (hs, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(@as(i32, @intCast((i *% 31 +% bi *% 17) % 101)) - 50)) * 0.0025);
        }
        const targs1 = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = K } },
            .{ .name = "N", .value = .{ .int = N } },
            .{ .name = "E", .value = .{ .int = E1 } },
            .{ .name = "ROWB", .value = .{ .int = 2 * K } },
        };

        // E=1 Plain
        {
            const o1 = try harness.allocGuardedTensor(&e1_arena, &.{ P1, N }, .bfloat16, false);
            const o2 = try harness.allocGuardedTensor(&e1_arena, &.{ P1, N }, .bfloat16, true);
            const ins = [_]qs.Tensor{ x1, wg1, offs1, tiles1 };
            const outs = [_]qs.Tensor{o1.view};
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_v1_decoded_e1_plain",
                .input_names = &.{ "x", "w", "offs", "tiles" },
                .output_names = &.{"out"},
                .source = v1_plain_src,
                .header = V1_DECODED_HEADER,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs1);
            defer v1.deinit(allocator);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ N / 128, 2, 1 }, .{ 128, 1, 1 });
            _ = try gg.encodeDecodedGather(ctx.dev, &ctx.pipelines, &enc, .{ .x = x1, .w = wg1, .offs = offs1, .tiles = tiles1, .out = o2.view, .groups = 2 });
            enc.end();
            _ = try cb.commitAndWait();
            try checkGuardTail(o1);
            try checkGuardTail(o2);
            try expectExactU16(o1.view.hostSlice(u16).?, o2.view.hostSlice(u16).?, "decoded_gather_e1_plain");
        }
        // E=1 GU
        {
            const o1 = try harness.allocGuardedTensor(&e1_arena, &.{ P1, N }, .bfloat16, false);
            const o2 = try harness.allocGuardedTensor(&e1_arena, &.{ P1, N }, .bfloat16, true);
            const ins = [_]qs.Tensor{ x1, wg1, wu1, offs1, tiles1, wts1, lim1 };
            const outs = [_]qs.Tensor{o1.view};
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_v1_decoded_e1_gu",
                .input_names = &.{ "x", "wg", "wu", "offs", "tiles", "wts", "lim" },
                .output_names = &.{"out"},
                .source = v1_gu_src,
                .header = V1_DECODED_HEADER,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs1);
            defer v1.deinit(allocator);
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ N / 64, 2, 1 }, .{ 128, 1, 1 });
            _ = try gg.encodeDecodedGatherGu(ctx.dev, &ctx.pipelines, &enc, .{ .x = x1, .wg = wg1, .wu = wu1, .offs = offs1, .tiles = tiles1, .wts = wts1, .lim = lim1, .out = o2.view, .groups = 2 });
            enc.end();
            _ = try cb.commitAndWait();
            try checkGuardTail(o1);
            try checkGuardTail(o2);
            try expectExactU16(o1.view.hostSlice(u16).?, o2.view.hostSlice(u16).?, "decoded_gather_e1_gu");
        }
    }
    std.debug.print("[PKG-C] 3/5 decoded_gather plain & GU (bf16/f16, lim=0/0.5, incl. E=1) 0-ULP vs v1 + f64 oracle: PASS\n", .{});
}

// ============================================================================
// 4. Sub-family 4: `gather_qmm` (TileScan + SegDb + Staged) — 0-ULP vs v1 + f64
// ============================================================================

fn fillPackedWeights(w: []u32, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const rnd = rng.random();
    for (w) |*word| word.* = rnd.int(u32);
}

fn fillFp4Scales(sc: []u8, seed: u64, include_all_codes: bool, allow_nan: bool) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const rnd = rng.random();
    for (sc, 0..) |*b, i| {
        if (include_all_codes and i < 256) {
            const c: u8 = @intCast(i);
            if (!allow_nan and (c == 0xff or (c & 0x7f) == 0x7f)) {
                b.* = 0x38;
            } else {
                b.* = c;
            }
        } else {
            // Reasonable finite exponent range to keep sums well-conditioned.
            b.* = @intCast(0x78 + (rnd.int(u8) % 10)); // e8m0 near 1..16 or e4m3 finite
        }
    }
}

fn fillNvfp4FiniteScales(sc: []u8, seed: u64) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const rnd = rng.random();
    for (sc) |*b| {
        var c = rnd.int(u8) & 0x7f; // positive e4m3
        if ((c & 0x7f) == 0x7f) c = 0x38;
        if (c > 0x50) c = @intCast(0x28 + (c % 0x20));
        if ((rnd.int(u8) & 1) != 0) c |= 0x80;
        b.* = c;
    }
}

fn fillSortedCounts(idx: []u32, counts: []const u32) void {
    var pos: usize = 0;
    for (counts, 0..) |cnt, e| {
        for (0..cnt) |_| {
            idx[pos] = @intCast(e);
            pos += 1;
        }
    }
    std.debug.assert(pos == idx.len);
}

test "gpu-pkg-c-parity: 4/5 gather_qmm TileScan + SegDb (all formats/plans/epilogues) + Staged (all 16 tiles + scatter) 0-ULP vs v1" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const v1_nax_hdr = try buildV1Fp4Header(allocator);
    defer allocator.free(v1_nax_hdr);
    const v1_mapped_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ v1_nax_hdr, v1_gqmm_mapped_hdr_metal });
    defer allocator.free(v1_mapped_hdr);
    const v1_staged_plain_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 0\n{s}\n", .{ v1_mapped_hdr, v1_gqmm_staged_hdr_metal });
    defer allocator.free(v1_staged_plain_hdr);

    // 4a. Tile Scan 0-ULP vs v1 across ragged runs & ALL 6 supported BM in {16, 32, 64, 96, 128, 256}
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
        const M: u32 = 340;
        const E: u32 = counts.len;
        const idx = try arena.allocTensor(&.{M}, .uint32);
        fillSortedCounts(idx.hostSlice(u32).?, &counts);

        for ([_]u32{ 16, 32, 64, 96, 128, 256 }) |bm| {
            const max_tiles = gg.gather_qmm.maxTilesFor(M, E, bm);
            const params_t = try arena.allocTensor(&.{3}, .int32);
            params_t.hostSlice(i32).?[0] = @intCast(M);
            params_t.hostSlice(i32).?[1] = @intCast(E);
            params_t.hostSlice(i32).?[2] = @intCast(max_tiles);

            const t1 = try harness.allocGuardedTensor(&arena, &.{@intCast(max_tiles * 4)}, .uint32, false);
            const c1 = try harness.allocGuardedTensor(&arena, &.{1}, .uint32, false);
            const t2 = try harness.allocGuardedTensor(&arena, &.{@intCast(max_tiles * 4)}, .uint32, true);
            const c2 = try harness.allocGuardedTensor(&arena, &.{1}, .uint32, true);

            const ins = [_]qs.Tensor{ idx, params_t };
            const outs = [_]qs.Tensor{ t1.view, c1.view };
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "BM", .value = .{ .int = @intCast(bm) } },
                .{ .name = "MAXE", .value = .{ .int = 2048 } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "msv_gqmm_tile_scan_v1",
                .input_names = &.{ "idx", "params" },
                .output_names = &.{ "tiles", "tile_count" },
                .source = v1_gqmm_scan_metal,
                .header = v1_nax_hdr,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{
                .idx = idx,
                .tiles = t2.view,
                .tile_count = c2.view,
                .n_experts = E,
                .bm = bm,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try checkGuardTail(t1);
            try checkGuardTail(c1);
            try checkGuardTail(t2);
            try checkGuardTail(c2);
            const n_tiles = c1.view.hostSlice(u32).?[0];
            try std.testing.expectEqual(n_tiles, c2.view.hostSlice(u32).?[0]);
            try expectExactU32(t1.view.hostSlice(u32).?[0 .. n_tiles * 4], t2.view.hostSlice(u32).?[0 .. n_tiles * 4], "tile_scan");
        }
    }

    // 4b. Seg/Db plain, row-mapped, and paired across affine 2/3/4/8-bit (G=32/64/128), MXFP4, NVFP4
    {
        const SegCase = struct {
            name: []const u8,
            fmt: gg.gather_qmm.QuantFormatSpec,
            n: u32,
            k: u32,
            plan: gg.gather_qmm.Plan,
            mapped: bool,
            paired: bool,
            fused_bank: bool = false,
            epi_kind: enum { none, swiglu, swiglu_clip1, swiglu_clip, swiglu_weighted, routed } = .none,
            esc: u32 = 0, // bit 0 gate, bit 1 up
            nan_probe: bool = false,
            x_nan_probe: bool = false,
            subnormal_probe: bool = false,
        };
        const seg_cases = [_]SegCase{
            .{ .name = "affine2_g32_db64_plain", .fmt = .{ .bits = 2, .group = 32, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false },
            .{ .name = "affine2_g32_seg64_paired_swiglu", .fmt = .{ .bits = 2, .group = 32, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .swiglu },
            .{ .name = "affine3_g64_seg64_unaligned", .fmt = .{ .bits = 3, .group = 64, .mx = false }, .n = 96, .k = 192, .plan = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false },
            .{ .name = "affine3_g64_seg64_paired_clip", .fmt = .{ .bits = 3, .group = 64, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .swiglu_clip },
            .{ .name = "affine4_g64_db32_mapped", .fmt = .{ .bits = 4, .group = 64, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 32, .bk = 64, .gx = 0, .pad = 0 }, .mapped = true, .paired = false },
            .{ .name = "affine4_g64_db96_plain", .fmt = .{ .bits = 4, .group = 64, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 }, .mapped = false, .paired = false },
            .{ .name = "affine4_g128_db96_gx32_paired_swiglu", .fmt = .{ .bits = 4, .group = 128, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .epi_kind = .swiglu },
            .{ .name = "affine8_g32_seg96_k128_paired_clip_wt", .fmt = .{ .bits = 8, .group = 32, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .swiglu_weighted },
            .{ .name = "mxfp4_g32_db64_plain_allcodes_nan", .fmt = .{ .bits = 4, .group = 32, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false, .nan_probe = true },
            .{ .name = "mxfp4_g32_db96_plain", .fmt = .{ .bits = 4, .group = 32, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 }, .mapped = false, .paired = false },
            .{ .name = "nvfp4_g16_db64_plain_all256_subnormals_nan", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false, .nan_probe = true, .x_nan_probe = true, .subnormal_probe = true },
            .{ .name = "nvfp4_g16_seg64_unaligned_plain", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 96, .k = 160, .plan = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = true, .paired = false, .subnormal_probe = true },
            .{ .name = "nvfp4_g16_seg128_k128_paired_routed_esc3", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .routed, .esc = 3 },
            .{ .name = "nvfp4_g16_db64_paired_swiglu_esc3_lim0", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .swiglu, .esc = 3, .nan_probe = true, .x_nan_probe = true },
            .{ .name = "nvfp4_g16_db64_paired_swiglu_esc3_lim1", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .swiglu_clip1, .esc = 3, .nan_probe = true, .x_nan_probe = true },
            .{ .name = "mxfp4_g32_db64_paired_clip_esc1", .fmt = .{ .bits = 4, .group = 32, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .epi_kind = .swiglu_clip, .esc = 1 },
            .{ .name = "mxfp4_g32_db64_paired_swiglu_esc2", .fmt = .{ .bits = 4, .group = 32, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .epi_kind = .swiglu, .esc = 2 },
        };

        const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
        const M: u32 = 340;
        const E: u32 = counts.len;
        const TOKENS: u32 = 96;

        for (seg_cases, 0..) |sc, sci| {
            var arena = try ctx.createArena(32 * 1024 * 1024);
            defer arena.deinit();

            const x_rows = if (sc.mapped) TOKENS else M;
            const x = try arena.allocTensor(&.{ @intCast(x_rows), 1, @intCast(sc.k) }, .bfloat16);
            harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xC400 +% sci, 0.25);
            if (sc.x_nan_probe) {
                // Mirror v1 `caseEveryFp4Code`: all-NaN token 3 and one-NaN token 7 in x.
                const xs = x.hostSlice(u16).?;
                @memset(xs[3 * sc.k .. 4 * sc.k], 0x7fc0);
                xs[7 * sc.k] = 0x7fc0;
            }

            const idx = try arena.allocTensor(&.{M}, .uint32);
            fillSortedCounts(idx.hostSlice(u32).?, &counts);
            const rmap = try arena.allocTensor(&.{M}, .uint32);
            for (rmap.hostSlice(u32).?, 0..) |*rv, i| rv.* = @intCast((i * 37 + 5) % TOKENS);

            const max_tiles = gg.gather_qmm.maxTilesFor(M, E, sc.plan.bm);
            const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
            const tile_count = try arena.allocTensor(&.{1}, .uint32);

            const w_n = if (sc.paired and sc.fused_bank) sc.n * 2 else sc.n;
            const w_cols = sc.k * sc.fmt.bits / 32;
            const n_groups = sc.k / sc.fmt.group;
            const sc_dt: qs.DType = if (sc.fmt.mx) .uint8 else .bfloat16;

            const w = try arena.allocTensor(&.{ E, @intCast(w_n), @intCast(w_cols) }, .uint32);
            const scales = try arena.allocTensor(&.{ E, @intCast(w_n), @intCast(n_groups) }, sc_dt);
            const biases = try arena.allocTensor(&.{ E, @intCast(w_n), @intCast(n_groups) }, .bfloat16);
            fillPackedWeights(w.hostSlice(u32).?, 0xC500 +% sci);
            if (sc.fmt.mx) {
                if (sc.fmt.group == 16) {
                    if (sc.nan_probe) {
                        // All 256 e4m3 codes (including all 14 subnormals 0x01..0x07, 0x81..0x87 and NaN 0x7f, 0xff)
                        // plus explicit all-16 e2m1 nibbles in w.
                        fillFp4Scales(scales.hostSlice(u8).?, 0xC600 +% sci, true, true);
                        const ws = w.hostSlice(u32).?;
                        ws[0] = 0x76543210;
                        ws[1] = 0xfedcba98;
                    } else {
                        fillNvfp4FiniteScales(scales.hostSlice(u8).?, 0xC600 +% sci);
                    }
                    if (sc.subnormal_probe) {
                        // Put pure subnormal e4m3 codes 0x01..0x07 on expert 0 col 16..22 so f64 oracle verifies exact 2^-9..7*2^-9 scaling!
                        const sc_s = scales.hostSlice(u8).?;
                        for (0..7) |sub_i| {
                            const col_base = (16 + sub_i) * n_groups;
                            @memset(sc_s[col_base .. col_base + n_groups], @intCast(sub_i + 1));
                        }
                    }
                } else {
                    fillFp4Scales(scales.hostSlice(u8).?, 0xC600 +% sci, sc.nan_probe, sc.nan_probe);
                }
            } else {
                harness.fillDeterministicBf16(scales.hostSlice(u16).?, 0xC600 +% sci, 0.08);
                harness.fillDeterministicBf16(biases.hostSlice(u16).?, 0xC700 +% sci, 0.02);
            }

            const up_w = if (sc.paired and !sc.fused_bank) try arena.allocTensor(&.{ E, @intCast(w_n), @intCast(w_cols) }, .uint32) else w;
            const up_scales = if (sc.paired and !sc.fused_bank) try arena.allocTensor(&.{ E, @intCast(w_n), @intCast(n_groups) }, sc_dt) else scales;
            const up_biases = if (sc.paired and !sc.fused_bank) try arena.allocTensor(&.{ E, @intCast(w_n), @intCast(n_groups) }, .bfloat16) else biases;
            if (sc.paired and !sc.fused_bank) {
                fillPackedWeights(up_w.hostSlice(u32).?, 0xC580 +% sci);
                if (sc.fmt.mx) {
                    if (sc.fmt.group == 16) fillNvfp4FiniteScales(up_scales.hostSlice(u8).?, 0xC680 +% sci) else fillFp4Scales(up_scales.hostSlice(u8).?, 0xC680 +% sci, false, false);
                } else {
                    harness.fillDeterministicBf16(up_scales.hostSlice(u16).?, 0xC680 +% sci, 0.08);
                    harness.fillDeterministicBf16(up_biases.hostSlice(u16).?, 0xC780 +% sci, 0.02);
                }
            }

            const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
            fillSigmoidTableBf16(sigtab.hostSlice(u16).?);
            const gsc = try arena.allocTensor(&.{E}, .bfloat16);
            const usc = try arena.allocTensor(&.{E}, .bfloat16);
            harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xC800 +% sci, 0.9);
            harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xC810 +% sci, 0.9);
            const rw = try arena.allocTensor(&.{M}, .float32);
            const row_wt = try arena.allocTensor(&.{M}, .float32);
            const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
            const dummy_bf16 = try arena.allocTensor(&.{16}, .bfloat16);
            harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xC820 +% sci, 0.6);
            harness.fillDeterministicF32(row_wt.hostSlice(f32).?, 0xC830 +% sci, 0.7);
            @memset(dummy_f32.hostSlice(f32).?, 0.0);
            @memset(dummy_bf16.hostSlice(u16).?, 0);

            const y1 = try harness.allocGuardedTensor(&arena, &.{ M, 1, @intCast(sc.n) }, .bfloat16, false);
            const y2 = try harness.allocGuardedTensor(&arena, &.{ M, 1, @intCast(sc.n) }, .bfloat16, true);

            // Compute tiles once via v2 tile scan (already verified 0-ULP vs v1 above).
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{
                    .idx = idx,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .n_experts = E,
                    .bm = sc.plan.bm,
                });
                enc.end();
                _ = try cb.commitAndWait();
            }

            const nw: u32 = if (sc.paired) sc.n * 2 else sc.n;
            const cols = (nw + 63) / 64;
            const grid_x = if (sc.plan.gx > 0) sc.plan.gx else cols;
            const grid_y = if (sc.plan.gx > 0) ((max_tiles + sc.plan.gx - 1) / sc.plan.gx) * cols else max_tiles;

            const v1_params = try arena.allocTensor(&.{4}, .int32);
            v1_params.hostSlice(i32).?[0] = @intCast(nw);
            v1_params.hostSlice(i32).?[1] = @intCast(sc.k);
            v1_params.hostSlice(i32).?[2] = @intCast(if (sc.paired and sc.fused_bank) sc.n else 0);
            v1_params.hostSlice(i32).?[3] = @bitCast(@as(f32, if (sc.epi_kind == .routed) 7.0 else 0.0));

            const outs_v1 = [_]qs.Tensor{y1.view};
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();

            if (!sc.mapped and !sc.paired) {
                const ins_v1 = [_]qs.Tensor{ x, w, scales, if (sc.fmt.mx) dummy_bf16 else biases, tiles, tile_count, v1_params };
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = @intCast(sc.fmt.group) } },
                    .{ .name = "BITS", .value = .{ .int = @intCast(sc.fmt.bits) } },
                    .{ .name = "MX", .value = .{ .int = @intFromBool(sc.fmt.mx) } },
                    .{ .name = "SCHED", .value = .{ .int = @intFromBool(sc.plan.sched == .db) } },
                    .{ .name = "ALIGN_N", .value = .{ .bool_ = (nw % 64 == 0) } },
                    .{ .name = "ALIGN_K", .value = .{ .bool_ = (sc.k % sc.plan.bk == 0) } },
                    .{ .name = "BM", .value = .{ .int = @intCast(sc.plan.bm) } },
                    .{ .name = "BK", .value = .{ .int = @intCast(sc.plan.bk) } },
                    .{ .name = "GX", .value = .{ .int = @intCast(sc.plan.gx) } },
                    .{ .name = "PAD", .value = .{ .int = @intCast(sc.plan.pad) } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_plain_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_plain_metal,
                    .header = v1_nax_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, 2, sc.plan.bm / 32 });
                _ = try gg.encodeGatherQmm(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = sc.fmt,
                    .x = x,
                    .w = w,
                    .scales = scales,
                    .biases = if (sc.fmt.mx) null else biases,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .rmap = null,
                    .y = y2.view,
                    .override_plan = sc.plan,
                });
                enc.end();
                _ = try cb.commitAndWait();
            } else {
                const epi_int: i32 = switch (sc.epi_kind) {
                    .none => 0,
                    .swiglu => 1,
                    .swiglu_clip1 => 1 + 1,
                    .swiglu_clip => 1 + 10,
                    .swiglu_weighted => 1 + 1,
                    .routed => -1,
                };
                const ins_v1 = [_]qs.Tensor{
                    x,                                  w,                                scales,
                    if (sc.fmt.mx) dummy_bf16 else biases, up_w,                          up_scales,
                    if (sc.fmt.mx) dummy_bf16 else up_biases, tiles,                      tile_count,
                    v1_params,                          sigtab,                           rmap,
                    if ((sc.esc & 1) != 0) gsc else sigtab, if ((sc.esc & 2) != 0) usc else sigtab,
                    if (sc.epi_kind == .routed) rw else dummy_f32, if (sc.epi_kind == .swiglu_weighted) row_wt else dummy_f32,
                };
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = @intCast(sc.fmt.group) } },
                    .{ .name = "BITS", .value = .{ .int = @intCast(sc.fmt.bits) } },
                    .{ .name = "MX", .value = .{ .int = @intFromBool(sc.fmt.mx) } },
                    .{ .name = "SCHED", .value = .{ .int = @intFromBool(sc.plan.sched == .db) } },
                    .{ .name = "ALIGN_N", .value = .{ .bool_ = (nw % 64 == 0) } },
                    .{ .name = "ALIGN_K", .value = .{ .bool_ = (sc.k % sc.plan.bk == 0) } },
                    .{ .name = "BM", .value = .{ .int = @intCast(sc.plan.bm) } },
                    .{ .name = "BK", .value = .{ .int = @intCast(sc.plan.bk) } },
                    .{ .name = "GX", .value = .{ .int = @intCast(sc.plan.gx) } },
                    .{ .name = "PAD", .value = .{ .int = @intCast(sc.plan.pad) } },
                    .{ .name = "EPI", .value = .{ .int = epi_int } },
                    .{ .name = "ESC", .value = .{ .int = @intCast(sc.esc) } },
                    .{ .name = "WEIGHTED", .value = .{ .bool_ = (sc.epi_kind == .swiglu_weighted) } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_mapped_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw", "row_wt" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_mapped_metal,
                    .header = v1_mapped_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, 2, sc.plan.bm / 32 });
                if (!sc.paired) {
                    _ = try gg.encodeGatherQmm(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = sc.fmt,
                        .x = x,
                        .w = w,
                        .scales = scales,
                        .biases = if (sc.fmt.mx) null else biases,
                        .tiles = tiles,
                        .tile_count = tile_count,
                        .rmap = rmap,
                        .y = y2.view,
                        .override_plan = sc.plan,
                    });
                } else {
                    const epi: gg.gather_qmm.EpilogueSpec = switch (sc.epi_kind) {
                        .swiglu => .{ .swiglu = .{ .sigtab = sigtab, .limit = 0 } },
                        .swiglu_clip1 => .{ .swiglu = .{ .sigtab = sigtab, .limit = 1 } },
                        .swiglu_clip => .{ .swiglu = .{ .sigtab = sigtab, .limit = 10 } },
                        .swiglu_weighted => .{ .swiglu = .{ .sigtab = sigtab, .limit = 1, .row_wt = row_wt } },
                        .routed => .{ .routed = .{ .rw = rw, .limit = 7.0 } },
                        .none => unreachable,
                    };
                    _ = try gg.encodeGatherQmmPaired(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = sc.fmt,
                        .x = x,
                        .w = w,
                        .scales = scales,
                        .biases = if (sc.fmt.mx) null else biases,
                        .up_w = up_w,
                        .up_scales = up_scales,
                        .up_biases = if (sc.fmt.mx) null else up_biases,
                        .fused_bank = sc.fused_bank,
                        .tiles = tiles,
                        .tile_count = tile_count,
                        .rmap = rmap,
                        .epilogue = epi,
                        .expert_scales = .{
                            .gate = if ((sc.esc & 1) != 0) gsc else null,
                            .up = if ((sc.esc & 2) != 0) usc else null,
                        },
                        .y = y2.view,
                        .dummy_f32 = dummy_f32,
                        .override_plan = sc.plan,
                    });
                }
                enc.end();
                _ = try cb.commitAndWait();
            }

            try checkGuardTail(y1);
            try checkGuardTail(y2);
            try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, sc.name);

            // Independent f64 oracle check across SegDb formats (plain & paired, incl. e4m3 subnormal cols 16..22 & x-NaN rows).
            const ys = y2.view.hostSlice(u16).?;
            const xs = x.hostSlice(u16).?;
            const idx_s = idx.hostSlice(u32).?;
            const rmap_s = rmap.hostSlice(u32).?;
            const w_s = w.hostSlice(u32).?;
            const up_w_s = up_w.hostSlice(u32).?;
            const sc_u8 = if (sc.fmt.mx) scales.hostSlice(u8).? else null;
            const sc_bf = if (!sc.fmt.mx) scales.hostSlice(u16).? else null;
            const bi_bf = if (!sc.fmt.mx) biases.hostSlice(u16).? else null;
            const up_sc_u8 = if (sc.fmt.mx) up_scales.hostSlice(u8).? else null;
            const up_sc_bf = if (!sc.fmt.mx) up_scales.hostSlice(u16).? else null;
            const up_bi_bf = if (!sc.fmt.mx) up_biases.hostSlice(u16).? else null;
            const gsc_s = gsc.hostSlice(u16).?;
            const usc_s = usc.hostSlice(u16).?;
            const rw_s = rw.hostSlice(f32).?;
            const rwt_s = row_wt.hostSlice(f32).?;
            const sig_s = sigtab.hostSlice(u16).?;
            const sample_rows = [_]u32{ 0, 3, 7, 70, 140, M - 1 };
            const sample_cols = [_]u32{ 0, 16, 17, 19, 22, sc.n - 1 };
            for (sample_rows) |r| {
                const ex = idx_s[r];
                const xr_idx = if (sc.mapped) rmap_s[r] else r;
                const x_row = xs[xr_idx * sc.k .. (xr_idx + 1) * sc.k];
                for (sample_cols) |c| {
                    const g_row_idx = ex * w_n + c;
                    const g_dot = gatherQmmDotF64(
                        sc.fmt,
                        x_row,
                        w_s[g_row_idx * w_cols .. (g_row_idx + 1) * w_cols],
                        if (sc_u8) |s| s[g_row_idx * n_groups .. (g_row_idx + 1) * n_groups] else null,
                        if (sc_bf) |s| s[g_row_idx * n_groups .. (g_row_idx + 1) * n_groups] else null,
                        if (bi_bf) |b| b[g_row_idx * n_groups .. (g_row_idx + 1) * n_groups] else null,
                        sc.k,
                    );
                    const got_bits = ys[r * sc.n + c];
                    const got_f = bf16ToF32(got_bits);
                    if (!sc.paired) {
                        if (g_dot.has_nan) {
                            try std.testing.expect(std.math.isNan(got_f));
                        } else if (std.math.isFinite(g_dot.sum) and @abs(g_dot.sum) < 1e20) {
                            const tol = 1.0 / 32.0 * @abs(g_dot.sum) + 2e-3 * g_dot.mag + 1e-4;
                            try std.testing.expect(@abs(@as(f64, got_f) - g_dot.sum) <= tol);
                        }
                    } else {
                        const u_row_idx = if (sc.fused_bank) ex * w_n + sc.n + c else ex * w_n + c;
                        const u_dot = gatherQmmDotF64(
                            sc.fmt,
                            x_row,
                            up_w_s[u_row_idx * w_cols .. (u_row_idx + 1) * w_cols],
                            if (up_sc_u8) |s| s[u_row_idx * n_groups .. (u_row_idx + 1) * n_groups] else null,
                            if (up_sc_bf) |s| s[u_row_idx * n_groups .. (u_row_idx + 1) * n_groups] else null,
                            if (up_bi_bf) |b| b[u_row_idx * n_groups .. (u_row_idx + 1) * n_groups] else null,
                            sc.k,
                        );
                        if (g_dot.has_nan or u_dot.has_nan) {
                            try std.testing.expect(std.math.isNan(got_f));
                        } else if (std.math.isFinite(g_dot.sum) and std.math.isFinite(u_dot.sum) and @abs(g_dot.sum) < 1e15 and @abs(u_dot.sum) < 1e15) {
                            var gv = g_dot.sum;
                            var uv = u_dot.sum;
                            if ((sc.esc & 1) != 0) gv *= bf16ToF32(gsc_s[ex]);
                            if ((sc.esc & 2) != 0) uv *= bf16ToF32(usc_s[ex]);
                            const ref: f64 = switch (sc.epi_kind) {
                                .routed => blk: {
                                    const g_c = @min(gv, 7.0);
                                    const u_c = std.math.clamp(uv, -7.0, 7.0);
                                    break :blk siluF64(g_c) * u_c * @as(f64, rw_s[r]);
                                },
                                .swiglu, .swiglu_clip1, .swiglu_clip, .swiglu_weighted => blk: {
                                    const lim_f: f64 = switch (sc.epi_kind) {
                                        .swiglu => 0.0,
                                        .swiglu_clip1, .swiglu_weighted => 1.0,
                                        .swiglu_clip => 10.0,
                                        else => unreachable,
                                    };
                                    var g_c = gv;
                                    var u_c = uv;
                                    if (lim_f > 0.0) {
                                        g_c = @min(g_c, lim_f);
                                        u_c = std.math.clamp(u_c, -lim_f, lim_f);
                                    }
                                    const gb = f32ToBf16(@floatCast(g_c));
                                    const sg: f64 = bf16ToF32(sig_s[gb]);
                                    var act = @as(f64, bf16ToF32(gb)) * sg * u_c;
                                    if (sc.epi_kind == .swiglu_weighted) act *= @as(f64, rwt_s[r]);
                                    break :blk act;
                                },
                                .none => unreachable,
                            };
                            const scale_mag = (@max(g_dot.mag, 1.0) * @max(@abs(uv), 1.0) + @max(u_dot.mag, 1.0) * @max(@abs(gv), 1.0));
                            const tol = 1.0 / 16.0 * @abs(ref) + 5e-3 * scale_mag + 5e-3;
                            try std.testing.expect(@abs(@as(f64, got_f) - ref) <= tol);
                        }
                    }
                }
            }
        }
    }

    // 4c. Staged FP4: ALL 16 unique register-staged tiles x BOTH MXFP4 & NVFP4 (64/64 graphs), independent v1 scan,
    //     f64 oracle, all-256 e4m3 codes + subnormals, paired SwiGLU & weighted, scatter k in {1,2,4,6,8},
    //     and gx={0,16,32} wraparound with max_tiles > gx.
    {
        const E: u32 = 8;
        const TOKENS: u32 = 24;
        const TOPK: u32 = 6;
        const M: u32 = TOKENS * TOPK; // 144 sorted pairs, 6 distinct experts per token
        const N: u32 = 256; // multiple of 64, 128, 256
        const K: u32 = 256; // multiple of 32, 64, 128

        var ridx_h: [M]u32 = undefined;
        var counts_h: [E]u32 = @splat(0);
        for (0..TOKENS) |tok| {
            for (0..TOPK) |j| {
                const ex: u32 = @intCast((tok + j) % E);
                ridx_h[tok * TOPK + j] = ex;
                counts_h[ex] += 1;
            }
        }
        var exp_off: [E]u32 = undefined;
        var acc: u32 = 0;
        for (0..E) |e| {
            exp_off[e] = acc;
            acc += counts_h[e];
        }
        var idx_h: [M]u32 = undefined;
        var rmap_h: [M]u32 = undefined;
        var cur = exp_off;
        for (0..TOKENS) |tok| {
            for (0..TOPK) |j| {
                const ex = ridx_h[tok * TOPK + j];
                const slot = cur[ex];
                cur[ex] += 1;
                idx_h[slot] = ex;
                rmap_h[slot] = @intCast(tok);
            }
        }

        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, 1, K }, .bfloat16);
        const x_tok = try arena.allocTensor(&.{ TOKENS, 1, K }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xC901, 0.25);
        harness.fillDeterministicBf16(x_tok.hostSlice(u16).?, 0xC902, 0.25);

        const idx = try arena.allocTensor(&.{M}, .uint32);
        const rmap = try arena.allocTensor(&.{M}, .uint32);
        const ridx = try arena.allocTensor(&.{M}, .uint32);
        @memcpy(idx.hostSlice(u32).?, &idx_h);
        @memcpy(rmap.hostSlice(u32).?, &rmap_h);
        @memcpy(ridx.hostSlice(u32).?, &ridx_h);

        const w_fused = try arena.allocTensor(&.{ E, 2 * N, K / 8 }, .uint32);
        const w_plain = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
        const sc_mx_fused = try arena.allocTensor(&.{ E, 2 * N, K / 32 }, .uint8);
        const sc_mx_plain = try arena.allocTensor(&.{ E, N, K / 32 }, .uint8);
        const sc_nv_fused = try arena.allocTensor(&.{ E, 2 * N, K / 16 }, .uint8);
        const sc_nv_plain = try arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
        fillPackedWeights(w_fused.hostSlice(u32).?, 0xC910);
        fillPackedWeights(w_plain.hostSlice(u32).?, 0xC911);
        fillFp4Scales(sc_mx_fused.hostSlice(u8).?, 0xC920, false, false);
        fillFp4Scales(sc_mx_plain.hostSlice(u8).?, 0xC921, false, false);
        fillNvfp4FiniteScales(sc_nv_fused.hostSlice(u8).?, 0xC922);
        fillNvfp4FiniteScales(sc_nv_plain.hostSlice(u8).?, 0xC923);
        // Pin pure e4m3 subnormals 0x01..0x07 into expert 0 cols 16..22 of sc_nv_plain for f64 oracle check.
        for (0..7) |sub_i| {
            const col_base = (16 + sub_i) * (K / 16);
            @memset(sc_nv_plain.hostSlice(u8).?[col_base .. col_base + (K / 16)], @intCast(sub_i + 1));
        }

        const sigtab = try arena.allocTensor(&.{65536}, .bfloat16);
        fillSigmoidTableBf16(sigtab.hostSlice(u16).?);
        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xC930, 0.85);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xC931, 0.85);
        const rw = try arena.allocTensor(&.{M}, .float32);
        const row_wt = try arena.allocTensor(&.{M}, .float32);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xC932, 0.5);
        harness.fillDeterministicF32(row_wt.hostSlice(f32).?, 0xC933, 0.7);
        const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
        const dummy_bf16 = try arena.allocTensor(&.{16}, .bfloat16);
        @memset(dummy_f32.hostSlice(f32).?, 0.0);
        @memset(dummy_bf16.hostSlice(u16).?, 0);

        // (i) All 16 tiles x BOTH MXFP4 & NVFP4 (plain + paired routed = 64/64 Staged graphs),
        //     with v1 and v2 each running their own TileScan!
        for (gg.graphs.STAGED_TILES, 0..) |st, ti| {
            const tile: gg.gather_qmm.StagedTile = .{ .bm = st.bm, .wm = st.wm, .wn = st.wn, .gx = 32, .bn = st.bn, .bk = st.bk };
            var tile_arena = try ctx.createArena(16 * 1024 * 1024);
            defer tile_arena.deinit();

            const max_tiles = gg.gather_qmm.maxTilesFor(M, E, tile.bm);
            const tiles_v1 = try tile_arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
            const tile_count_v1 = try tile_arena.allocTensor(&.{1}, .uint32);
            const tiles_v2 = try tile_arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
            const tile_count_v2 = try tile_arena.allocTensor(&.{1}, .uint32);
            {
                const scan_params = try tile_arena.allocTensor(&.{3}, .int32);
                scan_params.hostSlice(i32).?[0] = @intCast(M);
                scan_params.hostSlice(i32).?[1] = @intCast(E);
                scan_params.hostSlice(i32).?[2] = @intCast(max_tiles);
                const scan_ins = [_]qs.Tensor{ idx, scan_params };
                const scan_outs = [_]qs.Tensor{ tiles_v1, tile_count_v1 };
                const scan_targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "BM", .value = .{ .int = @intCast(tile.bm) } },
                    .{ .name = "MAXE", .value = .{ .int = 2048 } },
                };
                var v1_scan = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_tile_scan_4c_v1",
                    .input_names = &.{ "idx", "params" },
                    .output_names = &.{ "tiles", "tile_count" },
                    .source = v1_gqmm_scan_metal,
                    .header = v1_nax_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &scan_ins, &scan_outs, &scan_targs);
                defer v1_scan.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1_scan, &scan_ins, &scan_outs, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles_v2, .tile_count = tile_count_v2, .n_experts = E, .bm = tile.bm });
                enc.end();
                _ = try cb.commitAndWait();
                const nt = tile_count_v1.hostSlice(u32).?[0];
                try std.testing.expectEqual(nt, tile_count_v2.hostSlice(u32).?[0]);
                try expectExactU32(tiles_v1.hostSlice(u32).?[0 .. nt * 4], tiles_v2.hostSlice(u32).?[0 .. nt * 4], "staged_4c_scan");
            }

            const y1 = try harness.allocGuardedTensor(&tile_arena, &.{ M, 1, N }, .bfloat16, false);
            const y2 = try harness.allocGuardedTensor(&tile_arena, &.{ M, 1, N }, .bfloat16, true);
            const v1_params = try tile_arena.allocTensor(&.{4}, .int32);

            for ([_]bool{ false, true }) |is_nv| {
                const fmt: gg.gather_qmm.QuantFormatSpec = if (is_nv) .{ .bits = 4, .group = 16, .mx = true } else .{ .bits = 4, .group = 32, .mx = true };
                const sc_plain = if (is_nv) sc_nv_plain else sc_mx_plain;
                const sc_fused = if (is_nv) sc_nv_fused else sc_mx_fused;

                // Plain Staged
                {
                    try y1.resetSentinel();
                    try y2.resetSentinel();
                    v1_params.hostSlice(i32).?[0] = N;
                    v1_params.hostSlice(i32).?[1] = K;
                    v1_params.hostSlice(i32).?[2] = 0;
                    v1_params.hostSlice(i32).?[3] = 0;
                    const cols = N / tile.bn;
                    const grid_x = tile.gx;
                    const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                    const outs_v1 = [_]qs.Tensor{y1.view};
                    const ins_v1 = [_]qs.Tensor{ x, w_plain, sc_plain, dummy_bf16, w_plain, sc_plain, dummy_bf16, tiles_v1, tile_count_v1, v1_params, dummy_bf16, rmap, dummy_bf16, dummy_bf16, dummy_f32 };
                    const targs = [_]qmlx.custom_kernel.TemplateBinding{
                        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                        .{ .name = "GS", .value = .{ .int = @intCast(fmt.group) } },
                        .{ .name = "BITS", .value = .{ .int = 4 } },
                        .{ .name = "MX", .value = .{ .int = 1 } },
                        .{ .name = "BM", .value = .{ .int = @intCast(tile.bm) } },
                        .{ .name = "WM", .value = .{ .int = @intCast(tile.wm) } },
                        .{ .name = "WN", .value = .{ .int = @intCast(tile.wn) } },
                        .{ .name = "BN", .value = .{ .int = @intCast(tile.bn) } },
                        .{ .name = "BK", .value = .{ .int = @intCast(tile.bk) } },
                        .{ .name = "GX", .value = .{ .int = @intCast(tile.gx) } },
                        .{ .name = "AS", .value = .{ .int = 0 } },
                        .{ .name = "NW", .value = .{ .int = N } },
                        .{ .name = "KD", .value = .{ .int = K } },
                        .{ .name = "EPI", .value = .{ .int = 0 } },
                        .{ .name = "MAP", .value = .{ .bool_ = false } },
                        .{ .name = "ESC", .value = .{ .int = 0 } },
                    };
                    var v1 = try compileV1(allocator, &ctx, .{
                        .name = "msv_gqmm_staged_plain_v1",
                        .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                        .output_names = &.{"y"},
                        .source = v1_gqmm_staged_metal,
                        .header = v1_staged_plain_hdr,
                        .atomic_outputs = false,
                        .math_mode = .mlx_safe,
                    }, &ins_v1, &outs_v1, &targs);
                    defer v1.deinit(allocator);

                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                    _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .x = x,
                        .w = w_plain,
                        .scales = sc_plain,
                        .tiles = tiles_v2,
                        .tile_count = tile_count_v2,
                        .y = y2.view,
                        .override_tile = tile,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    try checkGuardTail(y1);
                    try checkGuardTail(y2);
                    try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_plain");

                    // Independent f64 oracle check on tile 0 for BOTH MXFP4 and NVFP4 (incl. subnormal cols 16..22).
                    if (ti == 0) {
                        const ys = y2.view.hostSlice(u16).?;
                        const xs = x.hostSlice(u16).?;
                        const ws = w_plain.hostSlice(u32).?;
                        const sc_s = sc_plain.hostSlice(u8).?;
                        const ng = K / fmt.group;
                        for ([_]u32{ 0, 17, 72, M - 1 }) |r| {
                            const ex = idx_h[r];
                            for ([_]u32{ 0, 16, 17, 19, 22, N - 1 }) |c| {
                                const w_row = ex * N + c;
                                const dot = gatherQmmDotF64(fmt, xs[r * K .. (r + 1) * K], ws[w_row * (K / 8) .. (w_row + 1) * (K / 8)], sc_s[w_row * ng .. (w_row + 1) * ng], null, null, K);
                                const got_f = bf16ToF32(ys[r * N + c]);
                                const tol = 1.0 / 32.0 * @abs(dot.sum) + 2e-3 * dot.mag + 1e-4;
                                try std.testing.expect(@abs(@as(f64, got_f) - dot.sum) <= tol);
                            }
                        }
                    }
                }

                // Paired routed Staged
                {
                    try y1.resetSentinel();
                    try y2.resetSentinel();
                    v1_params.hostSlice(i32).?[0] = 2 * N;
                    v1_params.hostSlice(i32).?[1] = K;
                    v1_params.hostSlice(i32).?[2] = N;
                    v1_params.hostSlice(i32).?[3] = @bitCast(@as(f32, 7.0));
                    const esc_mask: u32 = if (is_nv) 3 else 0;
                    const cols = (2 * N) / tile.bn;
                    const grid_x = tile.gx;
                    const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                    const outs_v1 = [_]qs.Tensor{y1.view};
                    const ins_v1 = [_]qs.Tensor{
                        x_tok, w_fused, sc_fused, dummy_bf16, w_fused, sc_fused, dummy_bf16, tiles_v1, tile_count_v1, v1_params, dummy_bf16, rmap,
                        if (is_nv) gsc else dummy_bf16, if (is_nv) usc else dummy_bf16, rw,
                    };
                    const targs = [_]qmlx.custom_kernel.TemplateBinding{
                        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                        .{ .name = "GS", .value = .{ .int = @intCast(fmt.group) } },
                        .{ .name = "BITS", .value = .{ .int = 4 } },
                        .{ .name = "MX", .value = .{ .int = 1 } },
                        .{ .name = "BM", .value = .{ .int = @intCast(tile.bm) } },
                        .{ .name = "WM", .value = .{ .int = @intCast(tile.wm) } },
                        .{ .name = "WN", .value = .{ .int = @intCast(tile.wn) } },
                        .{ .name = "BN", .value = .{ .int = @intCast(tile.bn) } },
                        .{ .name = "BK", .value = .{ .int = @intCast(tile.bk) } },
                        .{ .name = "GX", .value = .{ .int = @intCast(tile.gx) } },
                        .{ .name = "AS", .value = .{ .int = 0 } },
                        .{ .name = "NW", .value = .{ .int = 2 * N } },
                        .{ .name = "KD", .value = .{ .int = K } },
                        .{ .name = "EPI", .value = .{ .int = -1 } },
                        .{ .name = "MAP", .value = .{ .bool_ = true } },
                        .{ .name = "ESC", .value = .{ .int = @intCast(esc_mask) } },
                    };
                    var v1 = try compileV1(allocator, &ctx, .{
                        .name = "msv_gqmm_staged_pair_v1",
                        .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                        .output_names = &.{"y"},
                        .source = v1_gqmm_staged_metal,
                        .header = v1_staged_plain_hdr,
                        .atomic_outputs = false,
                        .math_mode = .mlx_safe,
                    }, &ins_v1, &outs_v1, &targs);
                    defer v1.deinit(allocator);

                    var cb = try ctx.beginCommandBuffer(false);
                    var enc = try cb.beginCompute();
                    try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                    _ = try gg.encodeGatherQmmStagedPaired(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .x = x_tok,
                        .w = w_fused,
                        .scales = sc_fused,
                        .up_w = w_fused,
                        .up_scales = sc_fused,
                        .fused_bank = true,
                        .tiles = tiles_v2,
                        .tile_count = tile_count_v2,
                        .rmap = rmap,
                        .epilogue = .{ .routed = .{ .rw = rw, .limit = 7.0 } },
                        .expert_scales = .{
                            .gate = if (is_nv) gsc else null,
                            .up = if (is_nv) usc else null,
                        },
                        .y = y2.view,
                        .dummy_f32 = dummy_f32,
                        .override_tile = tile,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();

                    try checkGuardTail(y1);
                    try checkGuardTail(y2);
                    try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_paired_routed");

                    // Independent f64 oracle check on tile 0 paired routed for BOTH MXFP4 & NVFP4.
                    if (ti == 0) {
                        const ys = y2.view.hostSlice(u16).?;
                        const xs = x_tok.hostSlice(u16).?;
                        const ws = w_fused.hostSlice(u32).?;
                        const sc_s = sc_fused.hostSlice(u8).?;
                        const gsc_s = gsc.hostSlice(u16).?;
                        const usc_s = usc.hostSlice(u16).?;
                        const rw_s = rw.hostSlice(f32).?;
                        const ng = K / fmt.group;
                        for ([_]u32{ 0, 17, 72, M - 1 }) |r| {
                            const ex = idx_h[r];
                            const tok = rmap_h[r];
                            for ([_]u32{ 0, 63, 191, N - 1 }) |c| {
                                const g_row = ex * (2 * N) + c;
                                const u_row = ex * (2 * N) + N + c;
                                const gd = gatherQmmDotF64(fmt, xs[tok * K .. (tok + 1) * K], ws[g_row * (K / 8) .. (g_row + 1) * (K / 8)], sc_s[g_row * ng .. (g_row + 1) * ng], null, null, K);
                                const ud = gatherQmmDotF64(fmt, xs[tok * K .. (tok + 1) * K], ws[u_row * (K / 8) .. (u_row + 1) * (K / 8)], sc_s[u_row * ng .. (u_row + 1) * ng], null, null, K);
                                var gv = gd.sum;
                                var uv = ud.sum;
                                if (is_nv) {
                                    gv *= bf16ToF32(gsc_s[ex]);
                                    uv *= bf16ToF32(usc_s[ex]);
                                }
                                const ref = siluF64(@min(gv, 7.0)) * std.math.clamp(uv, -7.0, 7.0) * @as(f64, rw_s[r]);
                                const got_f = bf16ToF32(ys[r * N + c]);
                                const mag = @max(gd.mag, 1.0) * @max(@abs(uv), 1.0) + @max(ud.mag, 1.0) * @max(@abs(gv), 1.0);
                                const tol = 1.0 / 16.0 * @abs(ref) + 5e-3 * mag + 5e-3;
                                try std.testing.expect(@abs(@as(f64, got_f) - ref) <= tol);
                            }
                        }
                    }
                }
            }
        }

        // (ii) Staged paired SwiGLU (limit=0 esc=3, limit=10 esc=2) vs v1 staged + weighted SwiGLU vs v1 mapped + all-256 e4m3 codes
        {
            const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
            const max_tiles = gg.gather_qmm.maxTilesFor(M, E, tile.bm);
            var epi_arena = try ctx.createArena(16 * 1024 * 1024);
            defer epi_arena.deinit();
            const tiles = try epi_arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
            const tile_count = try epi_arena.allocTensor(&.{1}, .uint32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = tile.bm });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // SwiGLU limit=0 (esc=3, NVFP4) & limit=10 (esc=2, MXFP4) vs v1 staged
            const SwiCase = struct { is_nv: bool, limit: u32, esc: u32 };
            for ([_]SwiCase{ .{ .is_nv = true, .limit = 0, .esc = 3 }, .{ .is_nv = false, .limit = 10, .esc = 2 } }) |scw| {
                const fmt: gg.gather_qmm.QuantFormatSpec = if (scw.is_nv) .{ .bits = 4, .group = 16, .mx = true } else .{ .bits = 4, .group = 32, .mx = true };
                const sc_fused = if (scw.is_nv) sc_nv_fused else sc_mx_fused;
                const y1 = try harness.allocGuardedTensor(&epi_arena, &.{ M, 1, N }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&epi_arena, &.{ M, 1, N }, .bfloat16, true);
                const v1_params = try epi_arena.allocTensor(&.{4}, .int32);
                v1_params.hostSlice(i32).?[0] = 2 * N;
                v1_params.hostSlice(i32).?[1] = K;
                v1_params.hostSlice(i32).?[2] = N;
                v1_params.hostSlice(i32).?[3] = 0;
                const cols = (2 * N) / tile.bn;
                const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                const ins_v1 = [_]qs.Tensor{
                    x_tok, w_fused, sc_fused, dummy_bf16, w_fused, sc_fused, dummy_bf16, tiles, tile_count, v1_params, sigtab, rmap,
                    if ((scw.esc & 1) != 0) gsc else sigtab, if ((scw.esc & 2) != 0) usc else sigtab, rw,
                };
                const outs_v1 = [_]qs.Tensor{y1.view};
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = @intCast(fmt.group) } },
                    .{ .name = "BITS", .value = .{ .int = 4 } },
                    .{ .name = "MX", .value = .{ .int = 1 } },
                    .{ .name = "BM", .value = .{ .int = 64 } },
                    .{ .name = "WM", .value = .{ .int = 4 } },
                    .{ .name = "WN", .value = .{ .int = 1 } },
                    .{ .name = "BN", .value = .{ .int = 64 } },
                    .{ .name = "BK", .value = .{ .int = 64 } },
                    .{ .name = "GX", .value = .{ .int = 32 } },
                    .{ .name = "AS", .value = .{ .int = 0 } },
                    .{ .name = "NW", .value = .{ .int = 2 * N } },
                    .{ .name = "KD", .value = .{ .int = K } },
                    .{ .name = "EPI", .value = .{ .int = @intCast(1 + scw.limit) } },
                    .{ .name = "MAP", .value = .{ .bool_ = true } },
                    .{ .name = "ESC", .value = .{ .int = @intCast(scw.esc) } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_staged_swiglu_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_staged_metal,
                    .header = v1_staged_plain_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ tile.gx, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                _ = try gg.encodeGatherQmmStagedPaired(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = fmt,
                    .x = x_tok,
                    .w = w_fused,
                    .scales = sc_fused,
                    .up_w = w_fused,
                    .up_scales = sc_fused,
                    .fused_bank = true,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .rmap = rmap,
                    .epilogue = .{ .swiglu = .{ .sigtab = sigtab, .limit = scw.limit } },
                    .expert_scales = .{
                        .gate = if ((scw.esc & 1) != 0) gsc else null,
                        .up = if ((scw.esc & 2) != 0) usc else null,
                    },
                    .y = y2.view,
                    .dummy_f32 = dummy_f32,
                    .override_tile = tile,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_paired_swiglu");
            }

            // Staged paired weighted SwiGLU (`row_wt`, limit=1, NVFP4) vs v1 mapped (`WEIGHTED=true`)
            {
                const y1 = try harness.allocGuardedTensor(&epi_arena, &.{ M, 1, N }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&epi_arena, &.{ M, 1, N }, .bfloat16, true);
                const v1_params = try epi_arena.allocTensor(&.{4}, .int32);
                v1_params.hostSlice(i32).?[0] = 2 * N;
                v1_params.hostSlice(i32).?[1] = K;
                v1_params.hostSlice(i32).?[2] = N;
                v1_params.hostSlice(i32).?[3] = 0;
                const cols = (2 * N) / 64;
                const grid_y = ((max_tiles + 31) / 32) * cols;
                const ins_v1 = [_]qs.Tensor{
                    x_tok, w_fused, sc_nv_fused, dummy_bf16, w_fused, sc_nv_fused, dummy_bf16, tiles, tile_count, v1_params, sigtab, rmap, gsc, usc, dummy_f32, row_wt,
                };
                const outs_v1 = [_]qs.Tensor{y1.view};
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "BITS", .value = .{ .int = 4 } },
                    .{ .name = "MX", .value = .{ .int = 1 } },
                    .{ .name = "SCHED", .value = .{ .int = 1 } },
                    .{ .name = "ALIGN_N", .value = .{ .bool_ = true } },
                    .{ .name = "ALIGN_K", .value = .{ .bool_ = true } },
                    .{ .name = "BM", .value = .{ .int = 64 } },
                    .{ .name = "BK", .value = .{ .int = 64 } },
                    .{ .name = "GX", .value = .{ .int = 32 } },
                    .{ .name = "PAD", .value = .{ .int = 0 } },
                    .{ .name = "EPI", .value = .{ .int = 2 } },
                    .{ .name = "ESC", .value = .{ .int = 3 } },
                    .{ .name = "WEIGHTED", .value = .{ .bool_ = true } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_staged_wt_ref_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw", "row_wt" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_mapped_metal,
                    .header = v1_mapped_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ 32, grid_y, 1 }, .{ 32, 2, 2 });
                _ = try gg.encodeGatherQmmStagedPaired(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = x_tok,
                    .w = w_fused,
                    .scales = sc_nv_fused,
                    .up_w = w_fused,
                    .up_scales = sc_nv_fused,
                    .fused_bank = true,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .rmap = rmap,
                    .epilogue = .{ .swiglu = .{ .sigtab = sigtab, .limit = 1, .row_wt = row_wt } },
                    .expert_scales = .{ .gate = gsc, .up = usc },
                    .y = y2.view,
                    .dummy_f32 = dummy_f32,
                    .override_tile = tile,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_paired_weighted_swiglu");
            }

            // Staged NVFP4 all-256 e4m3 scale codes (including all 14 subnormals + 0x7f/0xff NaN) + all-16 e2m1 + x NaN
            {
                const sc_all256 = try epi_arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
                fillFp4Scales(sc_all256.hostSlice(u8).?, 0xC990, true, true);
                const x_nan = try epi_arena.allocTensor(&.{ M, 1, K }, .bfloat16);
                @memcpy(x_nan.hostSlice(u16).?, x.hostSlice(u16).?);
                @memset(x_nan.hostSlice(u16).?[3 * K .. 4 * K], 0x7fc0);
                x_nan.hostSlice(u16).?[7 * K] = 0x7fc0;
                const y1 = try harness.allocGuardedTensor(&epi_arena, &.{ M, 1, N }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&epi_arena, &.{ M, 1, N }, .bfloat16, true);
                const v1_params = try epi_arena.allocTensor(&.{4}, .int32);
                v1_params.hostSlice(i32).?[0] = N;
                v1_params.hostSlice(i32).?[1] = K;
                v1_params.hostSlice(i32).?[2] = 0;
                v1_params.hostSlice(i32).?[3] = 0;
                const cols = N / tile.bn;
                const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                const ins_v1 = [_]qs.Tensor{ x_nan, w_plain, sc_all256, dummy_bf16, w_plain, sc_all256, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, dummy_bf16, dummy_bf16, dummy_f32 };
                const outs_v1 = [_]qs.Tensor{y1.view};
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "BITS", .value = .{ .int = 4 } },
                    .{ .name = "MX", .value = .{ .int = 1 } },
                    .{ .name = "BM", .value = .{ .int = 64 } },
                    .{ .name = "WM", .value = .{ .int = 4 } },
                    .{ .name = "WN", .value = .{ .int = 1 } },
                    .{ .name = "BN", .value = .{ .int = 64 } },
                    .{ .name = "BK", .value = .{ .int = 64 } },
                    .{ .name = "GX", .value = .{ .int = 32 } },
                    .{ .name = "AS", .value = .{ .int = 0 } },
                    .{ .name = "NW", .value = .{ .int = N } },
                    .{ .name = "KD", .value = .{ .int = K } },
                    .{ .name = "EPI", .value = .{ .int = 0 } },
                    .{ .name = "MAP", .value = .{ .bool_ = false } },
                    .{ .name = "ESC", .value = .{ .int = 0 } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_staged_all256_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_staged_metal,
                    .header = v1_staged_plain_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ tile.gx, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = x_nan,
                    .w = w_plain,
                    .scales = sc_all256,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .y = y2.view,
                    .override_tile = tile,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_nvfp4_all256_nan");
            }
        }

        // (iii) Staged token-order scatter across ALL k in {1, 2, 4, 6, 8} vs verbatim v1 GQMM_SCAT_K=k
        for ([_]u32{ 1, 2, 4, 6, 8 }) |scat_k| {
            var scat_arena = try ctx.createArena(16 * 1024 * 1024);
            defer scat_arena.deinit();
            const s_tok: u32 = 16;
            const s_m: u32 = s_tok * scat_k;
            const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
            const s_max_tiles = gg.gather_qmm.maxTilesFor(s_m, E, tile.bm);
            const s_idx = try scat_arena.allocTensor(&.{@intCast(s_m)}, .uint32);
            const s_rmap = try scat_arena.allocTensor(&.{@intCast(s_m)}, .uint32);
            const s_ridx = try scat_arena.allocTensor(&.{@intCast(s_m)}, .uint32);
            var s_counts: [E]u32 = @splat(0);
            for (0..s_tok) |tok| {
                for (0..scat_k) |j| {
                    const ex: u32 = @intCast((tok + j) % E);
                    s_ridx.hostSlice(u32).?[tok * scat_k + j] = ex;
                    s_counts[ex] += 1;
                }
            }
            var s_off: [E]u32 = undefined;
            var s_acc: u32 = 0;
            for (0..E) |e| {
                s_off[e] = s_acc;
                s_acc += s_counts[e];
            }
            var s_cur = s_off;
            for (0..s_tok) |tok| {
                for (0..scat_k) |j| {
                    const ex = s_ridx.hostSlice(u32).?[tok * scat_k + j];
                    const sl = s_cur[ex];
                    s_cur[ex] += 1;
                    s_idx.hostSlice(u32).?[sl] = ex;
                    s_rmap.hostSlice(u32).?[sl] = @intCast(tok);
                }
            }
            const s_x = try scat_arena.allocTensor(&.{ @intCast(s_m), 1, K }, .bfloat16);
            harness.fillDeterministicBf16(s_x.hostSlice(u16).?, 0xCA00 +% scat_k, 0.25);
            const s_tiles = try scat_arena.allocTensor(&.{@intCast(s_max_tiles * 4)}, .uint32);
            const s_tc = try scat_arena.allocTensor(&.{1}, .uint32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = s_idx, .tiles = s_tiles, .tile_count = s_tc, .n_experts = E, .bm = tile.bm });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const y1 = try harness.allocGuardedTensor(&scat_arena, &.{ @intCast(s_m), 1, N }, .bfloat16, false);
            const y2 = try harness.allocGuardedTensor(&scat_arena, &.{ @intCast(s_m), 1, N }, .bfloat16, true);
            const v1_params = try scat_arena.allocTensor(&.{4}, .int32);
            v1_params.hostSlice(i32).?[0] = N;
            v1_params.hostSlice(i32).?[1] = K;
            v1_params.hostSlice(i32).?[2] = 0;
            v1_params.hostSlice(i32).?[3] = 0;
            const v1_scat_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 1\n#define GQMM_SCAT_K {d}\n{s}\n", .{ v1_mapped_hdr, scat_k, v1_gqmm_staged_hdr_metal });
            defer allocator.free(v1_scat_hdr);
            const cols = N / tile.bn;
            const grid_y = ((s_max_tiles + tile.gx - 1) / tile.gx) * cols;
            const ins_v1 = [_]qs.Tensor{ s_x, w_plain, sc_nv_plain, dummy_bf16, w_plain, sc_nv_plain, dummy_bf16, s_tiles, s_tc, v1_params, dummy_bf16, s_rmap, dummy_bf16, dummy_bf16, dummy_f32, s_ridx };
            const outs_v1 = [_]qs.Tensor{y1.view};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "GS", .value = .{ .int = 16 } },
                .{ .name = "BITS", .value = .{ .int = 4 } },
                .{ .name = "MX", .value = .{ .int = 1 } },
                .{ .name = "BM", .value = .{ .int = 64 } },
                .{ .name = "WM", .value = .{ .int = 4 } },
                .{ .name = "WN", .value = .{ .int = 1 } },
                .{ .name = "BN", .value = .{ .int = 64 } },
                .{ .name = "BK", .value = .{ .int = 64 } },
                .{ .name = "GX", .value = .{ .int = 32 } },
                .{ .name = "AS", .value = .{ .int = 0 } },
                .{ .name = "NW", .value = .{ .int = N } },
                .{ .name = "KD", .value = .{ .int = K } },
                .{ .name = "EPI", .value = .{ .int = 0 } },
                .{ .name = "MAP", .value = .{ .bool_ = false } },
                .{ .name = "ESC", .value = .{ .int = 0 } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "msv_gqmm_staged_scatk_v1",
                .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw", "ridx" },
                .output_names = &.{"y"},
                .source = v1_gqmm_staged_metal,
                .header = v1_scat_hdr,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins_v1, &outs_v1, &targs);
            defer v1.deinit(allocator);

            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ tile.gx, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
            _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                .format = .{ .bits = 4, .group = 16, .mx = true },
                .x = s_x,
                .w = w_plain,
                .scales = sc_nv_plain,
                .tiles = s_tiles,
                .tile_count = s_tc,
                .scatter = .{ .rows = s_rmap, .ridx = s_ridx, .k = scat_k },
                .y = y2.view,
                .override_tile = tile,
            });
            enc.end();
            _ = try cb.commitAndWait();
            try checkGuardTail(y1);
            try checkGuardTail(y2);
            try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_scatter_k");
        }

        // (d) Explicit `gx` grid-swizzle wraparound parity (`max_tiles = 48 > gx = 16, 32`, plus `gx = 0` unswizzled).
        {
            var gx_arena = try ctx.createArena(32 * 1024 * 1024);
            defer gx_arena.deinit();
            const GX_E: u32 = 24;
            const GX_M: u32 = 1536; // 64 rows/expert -> 24 active tiles, max_tiles = 24 + 24 = 48 > 32 > 16!
            const GX_N: u32 = 128;
            const GX_K: u32 = 128;
            const gx_x = try gx_arena.allocTensor(&.{ GX_M, 1, GX_K }, .bfloat16);
            const gx_w = try gx_arena.allocTensor(&.{ GX_E, 2 * GX_N, GX_K / 8 }, .uint32);
            const gx_sc = try gx_arena.allocTensor(&.{ GX_E, 2 * GX_N, GX_K / 16 }, .uint8);
            const gx_idx = try gx_arena.allocTensor(&.{GX_M}, .uint32);
            const gx_rmap = try gx_arena.allocTensor(&.{GX_M}, .uint32);
            const gx_gsc = try gx_arena.allocTensor(&.{GX_E}, .bfloat16);
            const gx_usc = try gx_arena.allocTensor(&.{GX_E}, .bfloat16);
            const gx_rw = try gx_arena.allocTensor(&.{GX_M}, .float32);
            harness.fillDeterministicBf16(gx_x.hostSlice(u16).?, 0xCB01, 0.25);
            fillPackedWeights(gx_w.hostSlice(u32).?, 0xCB02);
            fillNvfp4FiniteScales(gx_sc.hostSlice(u8).?, 0xCB03);
            harness.fillDeterministicBf16(gx_gsc.hostSlice(u16).?, 0xCB04, 0.85);
            harness.fillDeterministicBf16(gx_usc.hostSlice(u16).?, 0xCB05, 0.85);
            harness.fillDeterministicF32(gx_rw.hostSlice(f32).?, 0xCB06, 0.5);
            for (0..GX_M) |i| {
                gx_idx.hostSlice(u32).?[i] = @intCast(i / (GX_M / GX_E));
                gx_rmap.hostSlice(u32).?[i] = @intCast(i);
            }
            const gx_max_tiles = gg.gather_qmm.maxTilesFor(GX_M, GX_E, 64);
            try std.testing.expect(gx_max_tiles > 32); // Guarantees wraparound for gx=16 AND gx=32.
            const gx_tiles = try gx_arena.allocTensor(&.{@intCast(gx_max_tiles * 4)}, .uint32);
            const gx_tc = try gx_arena.allocTensor(&.{1}, .uint32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = gx_idx, .tiles = gx_tiles, .tile_count = gx_tc, .n_experts = GX_E, .bm = 64 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const y1 = try harness.allocGuardedTensor(&gx_arena, &.{ GX_M, 1, GX_N }, .bfloat16, false);
            const y2 = try harness.allocGuardedTensor(&gx_arena, &.{ GX_M, 1, GX_N }, .bfloat16, true);
            const v1_params = try gx_arena.allocTensor(&.{4}, .int32);
            v1_params.hostSlice(i32).?[0] = 2 * GX_N;
            v1_params.hostSlice(i32).?[1] = GX_K;
            v1_params.hostSlice(i32).?[2] = GX_N;
            v1_params.hostSlice(i32).?[3] = @bitCast(@as(f32, 7.0));

            for ([_]u32{ 0, 16, 32 }) |gx_val| {
                try y1.resetSentinel();
                try y2.resetSentinel();
                const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = gx_val, .bn = 64, .bk = 64 };
                const cols = (2 * GX_N) / tile.bn;
                const grid_x = if (gx_val > 0) gx_val else cols;
                const grid_y = if (gx_val > 0) ((gx_max_tiles + gx_val - 1) / gx_val) * cols else gx_max_tiles;
                const ins_v1 = [_]qs.Tensor{ gx_x, gx_w, gx_sc, dummy_bf16, gx_w, gx_sc, dummy_bf16, gx_tiles, gx_tc, v1_params, dummy_bf16, gx_rmap, gx_gsc, gx_usc, gx_rw };
                const outs_v1 = [_]qs.Tensor{y1.view};
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "BITS", .value = .{ .int = 4 } },
                    .{ .name = "MX", .value = .{ .int = 1 } },
                    .{ .name = "BM", .value = .{ .int = 64 } },
                    .{ .name = "WM", .value = .{ .int = 4 } },
                    .{ .name = "WN", .value = .{ .int = 1 } },
                    .{ .name = "BN", .value = .{ .int = 64 } },
                    .{ .name = "BK", .value = .{ .int = 64 } },
                    .{ .name = "GX", .value = .{ .int = @intCast(gx_val) } },
                    .{ .name = "AS", .value = .{ .int = 0 } },
                    .{ .name = "NW", .value = .{ .int = 2 * GX_N } },
                    .{ .name = "KD", .value = .{ .int = GX_K } },
                    .{ .name = "EPI", .value = .{ .int = -1 } },
                    .{ .name = "MAP", .value = .{ .bool_ = false } },
                    .{ .name = "ESC", .value = .{ .int = 3 } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_staged_gx_wrap_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_staged_metal,
                    .header = v1_staged_plain_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                _ = try gg.encodeGatherQmmStagedPaired(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = gx_x,
                    .w = gx_w,
                    .scales = gx_sc,
                    .up_w = gx_w,
                    .up_scales = gx_sc,
                    .fused_bank = true,
                    .tiles = gx_tiles,
                    .tile_count = gx_tc,
                    .epilogue = .{ .routed = .{ .rw = gx_rw, .limit = 7.0 } },
                    .expert_scales = .{ .gate = gx_gsc, .up = gx_usc },
                    .y = y2.view,
                    .dummy_f32 = dummy_f32,
                    .override_tile = tile,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_gx_wrap");
            }
        }

        // (e) Single-expert (`E=1`) edge case for TileScan + SegDb + Staged (plain & paired)
        {
            var e1_arena = try ctx.createArena(16 * 1024 * 1024);
            defer e1_arena.deinit();
            const E1: u32 = 1;
            const M1: u32 = 70;
            const N1: u32 = 128;
            const K1: u32 = 128;
            const x1 = try e1_arena.allocTensor(&.{ M1, 1, K1 }, .bfloat16);
            const w1 = try e1_arena.allocTensor(&.{ E1, N1, K1 / 8 }, .uint32);
            const sc1 = try e1_arena.allocTensor(&.{ E1, N1, K1 / 16 }, .uint8);
            const idx1 = try e1_arena.allocTensor(&.{M1}, .uint32);
            const rmap1 = try e1_arena.allocTensor(&.{M1}, .uint32);
            harness.fillDeterministicBf16(x1.hostSlice(u16).?, 0xCE01, 0.3);
            fillPackedWeights(w1.hostSlice(u32).?, 0xCE02);
            fillNvfp4FiniteScales(sc1.hostSlice(u8).?, 0xCE03);
            @memset(idx1.hostSlice(u32).?, 0);
            for (0..M1) |i| rmap1.hostSlice(u32).?[i] = @intCast(i);
            const mt1 = gg.gather_qmm.maxTilesFor(M1, E1, 64);
            const t1 = try e1_arena.allocTensor(&.{@intCast(mt1 * 4)}, .uint32);
            const tc1 = try e1_arena.allocTensor(&.{1}, .uint32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx1, .tiles = t1, .tile_count = tc1, .n_experts = E1, .bm = 64 });
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expectEqual(@as(u32, 2), tc1.hostSlice(u32).?[0]);
            }
            const v1_p1 = try e1_arena.allocTensor(&.{4}, .int32);
            v1_p1.hostSlice(i32).?[0] = N1;
            v1_p1.hostSlice(i32).?[1] = K1;
            v1_p1.hostSlice(i32).?[2] = 0;
            v1_p1.hostSlice(i32).?[3] = 0;
            // E=1 SegDb NVFP4 plain
            {
                const y1 = try harness.allocGuardedTensor(&e1_arena, &.{ M1, 1, N1 }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&e1_arena, &.{ M1, 1, N1 }, .bfloat16, true);
                const ins_v1 = [_]qs.Tensor{ x1, w1, sc1, dummy_bf16, t1, tc1, v1_p1 };
                const outs_v1 = [_]qs.Tensor{y1.view};
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "BITS", .value = .{ .int = 4 } },
                    .{ .name = "MX", .value = .{ .int = 1 } },
                    .{ .name = "SCHED", .value = .{ .int = 1 } },
                    .{ .name = "ALIGN_N", .value = .{ .bool_ = true } },
                    .{ .name = "ALIGN_K", .value = .{ .bool_ = true } },
                    .{ .name = "BM", .value = .{ .int = 64 } },
                    .{ .name = "BK", .value = .{ .int = 64 } },
                    .{ .name = "GX", .value = .{ .int = 32 } },
                    .{ .name = "PAD", .value = .{ .int = 0 } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_e1_segdb_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_plain_metal,
                    .header = v1_nax_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);
                const cols = N1 / 64;
                const grid_y = ((mt1 + 31) / 32) * cols;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ 32, grid_y, 1 }, .{ 32, 2, 2 });
                _ = try gg.encodeGatherQmm(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = x1,
                    .w = w1,
                    .scales = sc1,
                    .tiles = t1,
                    .tile_count = tc1,
                    .y = y2.view,
                    .override_plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 },
                });
                enc.end();
                _ = try cb.commitAndWait();
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "gather_qmm_e1_segdb");
            }
            // E=1 Staged NVFP4 plain
            {
                const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
                const y1 = try harness.allocGuardedTensor(&e1_arena, &.{ M1, 1, N1 }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&e1_arena, &.{ M1, 1, N1 }, .bfloat16, true);
                const ins_v1 = [_]qs.Tensor{ x1, w1, sc1, dummy_bf16, w1, sc1, dummy_bf16, t1, tc1, v1_p1, dummy_bf16, rmap1, dummy_bf16, dummy_bf16, dummy_f32 };
                const outs_v1 = [_]qs.Tensor{y1.view};
                const targs = [_]qmlx.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                    .{ .name = "GS", .value = .{ .int = 16 } },
                    .{ .name = "BITS", .value = .{ .int = 4 } },
                    .{ .name = "MX", .value = .{ .int = 1 } },
                    .{ .name = "BM", .value = .{ .int = 64 } },
                    .{ .name = "WM", .value = .{ .int = 4 } },
                    .{ .name = "WN", .value = .{ .int = 1 } },
                    .{ .name = "BN", .value = .{ .int = 64 } },
                    .{ .name = "BK", .value = .{ .int = 64 } },
                    .{ .name = "GX", .value = .{ .int = 32 } },
                    .{ .name = "AS", .value = .{ .int = 0 } },
                    .{ .name = "NW", .value = .{ .int = N1 } },
                    .{ .name = "KD", .value = .{ .int = K1 } },
                    .{ .name = "EPI", .value = .{ .int = 0 } },
                    .{ .name = "MAP", .value = .{ .bool_ = false } },
                    .{ .name = "ESC", .value = .{ .int = 0 } },
                };
                var v1 = try compileV1(allocator, &ctx, .{
                    .name = "msv_gqmm_e1_staged_v1",
                    .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                    .output_names = &.{"y"},
                    .source = v1_gqmm_staged_metal,
                    .header = v1_staged_plain_hdr,
                    .atomic_outputs = false,
                    .math_mode = .mlx_safe,
                }, &ins_v1, &outs_v1, &targs);
                defer v1.deinit(allocator);
                const cols = N1 / tile.bn;
                const grid_y = ((mt1 + tile.gx - 1) / tile.gx) * cols;
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ tile.gx, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = x1,
                    .w = w1,
                    .scales = sc1,
                    .tiles = t1,
                    .tile_count = tc1,
                    .y = y2.view,
                    .override_tile = tile,
                });
                enc.end();
                _ = try cb.commitAndWait();
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "gather_qmm_e1_staged");
            }
        }
    }
    std.debug.print("[PKG-C] 4/5 gather_qmm TileScan(6 BMs) + 17 SegDb + 64/64 Staged + SwiGLU/weighted + scatter k={{1,2,4,6,8}} + gx={{0,16,32}} wrap + E=1 + f64 oracle: PASS\n", .{});
}

// ============================================================================
// 5. Compiled GPU Mutants across all 4 Package C sub-families
// ============================================================================

fn compileUniqueMutantPsoFc(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_src: []const u8,
    math_mode: qs.types.MathMode,
    needle: []const u8,
    replacement: []const u8,
    fc: *const qs.FnConstants,
) !qs.Pipeline {
    var hits: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, msl_src, pos, needle)) |idx| {
        hits += 1;
        pos = idx + 1;
    }
    if (hits != 1) return error.MutantNeedleNotUnique;
    const at = std.mem.indexOf(u8, msl_src, needle).?;
    const patched = try allocator.alloc(u8, msl_src.len - needle.len + replacement.len);
    defer allocator.free(patched);
    @memcpy(patched[0..at], msl_src[0..at]);
    @memcpy(patched[at .. at + replacement.len], replacement);
    @memcpy(patched[at + replacement.len ..], msl_src[at + needle.len ..]);
    return ctx.dev.compileKernelFc(.msl, patched, fn_name_z, math_mode, fc);
}

fn expectMissingFnConstantsRefused(
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_src: []const u8,
    math_mode: qs.types.MathMode,
) !void {
    const res = ctx.dev.compileKernelFc(.msl, msl_src, fn_name_z, math_mode, &.none);
    if (res) |pso| {
        var p_mut = pso;
        p_mut.deinit();
        return error.MissingFnConstantWasNotRefused;
    } else |err| {
        try std.testing.expectEqual(qs.Error.PipelineCompileFailed, err);
    }
}

fn runGpuMutantSuiteFc(
    comptime CtxT: type,
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    label: []const u8,
    fn_name_z: [:0]const u8,
    msl_src: []const u8,
    math_mode: qs.types.MathMode,
    fc: *const qs.FnConstants,
    outputs: []const harness.OutputPair,
    cases: []const harness.MutantExpectation,
    user_ctx: CtxT,
    runFn: *const fn (*qs.Context, qs.Pipeline, *const qs.FnConstants, CtxT) anyerror!void,
) !void {
    try expectMissingFnConstantsRefused(ctx, fn_name_z, msl_src, math_mode);
    for (cases) |c| {
        var mut_pso = try compileUniqueMutantPsoFc(
            allocator,
            ctx,
            fn_name_z,
            msl_src,
            math_mode,
            c.patch.needle,
            c.patch.replacement,
            fc,
        );
        defer mut_pso.deinit();
        for (outputs) |o| try o.v2.resetSentinel();
        try runFn(ctx, mut_pso, fc, user_ctx);
        for (c.killed_outputs) |ko| {
            const pair = outputs[ko.output_idx];
            try checkGuardTail(pair.v1);
            try checkGuardTail(pair.v2);
            var diffs: usize = 0;
            switch (pair.v1.dtype) {
                .bfloat16, .float16 => {
                    const a = pair.v1.view.hostSlice(u16).?;
                    const b = pair.v2.view.hostSlice(u16).?;
                    for (a, b) |va, vb| if (va != vb) {
                        diffs += 1;
                    };
                },
                .float32, .uint32 => {
                    const a = pair.v1.view.hostSlice(u32).?;
                    const b = pair.v2.view.hostSlice(u32).?;
                    for (a, b) |va, vb| if (va != vb) {
                        diffs += 1;
                    };
                },
                else => return error.UnsupportedDType,
            }
            if (diffs < ko.min_kills) {
                std.debug.print("[PKG-C MUTANT SURVIVED] {s}/{s}: diffs={d} < min_kills={d}\n", .{ label, c.patch.name, diffs, ko.min_kills });
                return error.MutantSurvived;
            }
        }
    }
}

fn compileUniqueMutantPso(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    fn_name_z: [:0]const u8,
    msl_src: []const u8,
    math_mode: qs.types.MathMode,
    needle: []const u8,
    replacement: []const u8,
) !qs.Pipeline {
    var hits: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, msl_src, pos, needle)) |idx| {
        hits += 1;
        pos = idx + 1;
    }
    if (hits != 1) return error.MutantNeedleNotUnique;
    const at = std.mem.indexOf(u8, msl_src, needle).?;
    const patched = try allocator.alloc(u8, msl_src.len - needle.len + replacement.len);
    defer allocator.free(patched);
    @memcpy(patched[0..at], msl_src[0..at]);
    @memcpy(patched[at .. at + replacement.len], replacement);
    @memcpy(patched[at + replacement.len ..], msl_src[at + needle.len ..]);
    return ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fn_name_z,
        .msl_source = patched,
        .math_mode = math_mode,
    });
}

/// Proves a dropped-last-row mutant actually executed (matching ref on kept cells) while
/// leaving at least `min_dropped` cells at the V2 sentinel (caught by parity & sentinel checks).
fn assertDropLastRowKilled(v1_gt: harness.GuardedTensor, mut_gt: harness.GuardedTensor, min_written: usize, min_dropped: usize) !void {
    try checkGuardTail(v1_gt);
    try checkGuardTail(mut_gt);
    var written: usize = 0;
    var dropped: usize = 0;
    switch (v1_gt.dtype) {
        .bfloat16, .float16 => {
            const a = v1_gt.view.hostSlice(u16).?;
            const b = mut_gt.view.hostSlice(u16).?;
            for (a, b) |va, vb| {
                if (vb == harness.SENTINEL_BF16_V2) {
                    if (va != harness.SENTINEL_BF16_V1) dropped += 1;
                } else {
                    written += 1;
                }
            }
        },
        .float32 => {
            const a = v1_gt.view.hostSlice(u32).?;
            const b = mut_gt.view.hostSlice(u32).?;
            for (a, b) |va, vb| {
                if (vb == harness.SENTINEL_F32_BITS_V2) {
                    if (va != harness.SENTINEL_F32_BITS_V1) dropped += 1;
                } else {
                    written += 1;
                }
            }
        },
        else => return error.UnsupportedDType,
    }
    try std.testing.expect(written >= min_written);
    try std.testing.expect(dropped >= min_dropped);
}

/// Proves a swapped-slot dispatch mutant executed (wrote non-sentinel values, guard tail clean)
/// and produced at least 1 strict mismatch against the unmutated reference.
fn assertSwapSlotKilled(v1_gt: harness.GuardedTensor, mut_gt: harness.GuardedTensor) !void {
    try checkGuardTail(v1_gt);
    try checkGuardTail(mut_gt);
    var strict_kills: usize = 0;
    var written: usize = 0;
    switch (v1_gt.dtype) {
        .bfloat16, .float16 => {
            const a = v1_gt.view.hostSlice(u16).?;
            const b = mut_gt.view.hostSlice(u16).?;
            for (a, b) |va, vb| {
                if (vb != harness.SENTINEL_BF16_V2) {
                    written += 1;
                    if (va != vb) strict_kills += 1;
                }
            }
        },
        .float32 => {
            const a = v1_gt.view.hostSlice(u32).?;
            const b = mut_gt.view.hostSlice(u32).?;
            for (a, b) |va, vb| {
                if (vb != harness.SENTINEL_F32_BITS_V2) {
                    written += 1;
                    if (va != vb) strict_kills += 1;
                }
            }
        },
        else => return error.UnsupportedDType,
    }
    try std.testing.expect(written > 0);
    try std.testing.expect(strict_kills >= 1);
}

test "gpu-pkg-c-parity: 5/5 compiled GPU mutants killed across all 4 Package C sub-families (dual-sentinel positive controls)" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Mutant Suite A: NarrowGemmN32Core (tree reduction bug & missing step B)
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const L: u32 = 37;
        const K: u32 = 512;
        const x = try arena.allocTensor(&.{ L, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ 32, K }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xD101, 0.5);
        harness.fillDeterministicBf16(w.hostSlice(u16).?, 0xD102, 0.25);

        const y_ref = try harness.allocGuardedTensor(&arena, &.{ L, 32 }, .bfloat16, false);
        const y_mut = try harness.allocGuardedTensor(&arena, &.{ L, 32 }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeNarrowGemmN32(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .w = w, .y = y_ref.view });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const NarrowCtx = struct { x: qs.Tensor, w: qs.Tensor, y: qs.Tensor };
        const runNarrow = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, fc: *const qs.FnConstants, u: NarrowCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.narrow.NarrowArg) = .init(.{
                    .x = u.x.facts(),
                    .w = u.w.facts(),
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.narrow.NARROW_N32_CONTRACT, .metal, &facts, {})).ticket();
                const root = gg.graphs.graph_gemm_gather_narrow_n32_bf16.single;
                const p: gg.graphs.NarrowGemmN32Params = .{ .l_rows = 37 };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(tk, pso, fc);
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(u.w, comptime gg.common.bufSlot(root, "w"));
                try enc.setTensor(u.y, comptime gg.common.bufSlot(root, "y"));
                try enc.setValue(gg.graphs.NarrowGemmN32Params, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ 1, (37 + 15) / 16, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{.{ .name = "y", .v1 = y_ref, .v2 = y_mut }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "narrow_drop_step_b",
                    .site_class = .quantization,
                    .needle = "part[sg * 512u + uint(fm + 8 * i) * 32u + uint(16 * tn + fn + j)] = ca[e] + cb[e];",
                    .replacement = "part[sg * 512u + uint(fm + 8 * i) * 32u + uint(16 * tn + fn + j)] = ca[e];",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{
                    .name = "narrow_drop_upper_tree",
                    .site_class = .reduction,
                    .needle = "(part[6u * 512u + base0] + part[7u * 512u + base0])",
                    .replacement = "(part[6u * 512u + base0] + 0.0f)",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        var narrow_fc: qs.FnConstants = .{};
        try narrow_fc.putInt32(0, @intCast(K));
        try runGpuMutantSuiteFc(
            NarrowCtx,
            allocator,
            &ctx,
            "narrow_n32",
            fusion_gen.gemm_gather_narrow_n32_bf16_metal_fn,
            fusion_gen.gemm_gather_narrow_n32_bf16_metal_msl,
            fusion_gen.gemm_gather_narrow_n32_bf16_metal_math_mode,
            &narrow_fc,
            &outputs,
            &cases,
            .{ .x = x, .w = w, .y = y_mut.view },
            runNarrow,
        );
        // Dropped-last-row mutant: `if (row < L)` -> `if (row + 1 < L)` drops row L-1 (32 elems).
        {
            var mut_pso = try compileUniqueMutantPsoFc(
                allocator,
                &ctx,
                fusion_gen.gemm_gather_narrow_n32_bf16_metal_fn,
                fusion_gen.gemm_gather_narrow_n32_bf16_metal_msl,
                fusion_gen.gemm_gather_narrow_n32_bf16_metal_math_mode,
                "if (row < L) {",
                "if (row + 1 < L) {",
                &narrow_fc,
            );
            defer mut_pso.deinit();
            try y_mut.resetSentinel();
            try runNarrow(&ctx, mut_pso, &narrow_fc, .{ .x = x, .w = w, .y = y_mut.view });
            try assertDropLastRowKilled(y_ref, y_mut, (L - 1) * 32, 32);
        }
        // Swapped-slot mutant (`x` <-> `w` on L=32, K=512 where both buffers have identical byte size).
        {
            const xs = try arena.allocTensor(&.{ 32, K }, .bfloat16);
            harness.fillDeterministicBf16(xs.hostSlice(u16).?, 0xD111, 0.45);
            const ys_ref = try harness.allocGuardedTensor(&arena, &.{ 32, 32 }, .bfloat16, false);
            const ys_mut = try harness.allocGuardedTensor(&arena, &.{ 32, 32 }, .bfloat16, true);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeNarrowGemmN32(ctx.dev, &ctx.pipelines, &enc, .{ .x = xs, .w = w, .y = ys_ref.view });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const pso = try gg.common.compilePipelineFc(ctx.dev, &ctx.pipelines, .{
                .fn_name_z = fusion_gen.gemm_gather_narrow_n32_bf16_metal_fn,
                .msl_source = fusion_gen.gemm_gather_narrow_n32_bf16_metal_msl,
                .math_mode = fusion_gen.gemm_gather_narrow_n32_bf16_metal_math_mode,
            }, &narrow_fc);
            const facts: qs.op_contract.Facts(gg.narrow.NarrowArg) = .init(.{ .x = xs.facts(), .w = w.facts(), .y = ys_mut.view.facts() });
            const tk = (try qs.op_contract.validate(&gg.narrow.NARROW_N32_CONTRACT, .metal, &facts, {})).ticket();
            const root = gg.graphs.graph_gemm_gather_narrow_n32_bf16.single;
            const p: gg.graphs.NarrowGemmN32Params = .{ .l_rows = 32 };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(tk, pso, &narrow_fc);
            try enc.setTensorReadOnly(w, comptime gg.common.bufSlot(root, "x"));
            try enc.setTensorReadOnly(xs, comptime gg.common.bufSlot(root, "w"));
            try enc.setTensor(ys_mut.view, comptime gg.common.bufSlot(root, "y"));
            try enc.setValue(gg.graphs.NarrowGemmN32Params, &p, comptime gg.common.paramsSlot(root));
            try enc.launchThreadgroups(tk, .{ 1, 2, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try assertSwapSlotKilled(ys_ref, ys_mut);
        }
    }

    // Mutant Suite B: MlxGemmNtCore (out_round_mode bypass & K-loop skip)
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const M: u32 = 40;
        const N: u32 = 128;
        const K: u32 = 512;
        const a = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const b = try arena.allocTensor(&.{ N, K }, .bfloat16);
        harness.fillDeterministicBf16(a.hostSlice(u16).?, 0xD201, 0.4);
        harness.fillDeterministicBf16(b.hostSlice(u16).?, 0xD202, 0.3);

        const y_ref = try harness.allocGuardedTensor(&arena, &.{ M, N }, .float32, false);
        const y_mut = try harness.allocGuardedTensor(&arena, &.{ M, N }, .float32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeMlxGemmNt(ctx.dev, &ctx.pipelines, &enc, .{ .a = a, .b = b, .y = y_ref.view, .mma_dtype = .float32, .out_round = .bfloat16, .blocked = false });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const MlxCtx = struct { a: qs.Tensor, b: qs.Tensor, y: qs.Tensor };
        const runMlx = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, fc: *const qs.FnConstants, u: MlxCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.mlx_gemm.MlxGemmArg) = .init(.{
                    .a = u.a.facts(),
                    .b = u.b.facts(),
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.mlx_gemm.MLX_GEMM_NT_CONTRACT, .metal, &facts, .{ .mma_dtype = .float32, .out_round = .bfloat16, .blocked = false })).ticket();
                const root = gg.graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_single.single;
                const p: gg.graphs.MlxGemmNtParams = .{ .m_rows = 40, .n_cols = 128, .k_dim = 512 };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(tk, pso, fc);
                try enc.setTensorReadOnly(u.a, comptime gg.common.bufSlot(root, "a"));
                try enc.setTensorReadOnly(u.b, comptime gg.common.bufSlot(root, "b"));
                try enc.setTensor(u.y, comptime gg.common.bufSlot(root, "y"));
                try enc.setValue(gg.graphs.MlxGemmNtParams, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ 2, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{.{ .name = "y", .v1 = y_ref, .v2 = y_mut }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "mlx_gemm_skip_bf16_round",
                    .site_class = .rounding,
                    .needle = "if (out_round_mode == 1u) {",
                    .replacement = "if (out_round_mode == 99u) {",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{
                    .name = "mlx_gemm_drop_half_k",
                    .site_class = .bounds,
                    .needle = "const int gemm_k_iterations_aligned = K / BK;",
                    .replacement = "const int gemm_k_iterations_aligned = (K / BK) > 1 ? (K / BK - 1) : 0;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        var mlx_fc: qs.FnConstants = .{};
        try mlx_fc.putBool(0, false);
        try mlx_fc.putBool(1, true);
        try mlx_fc.putBool(2, true);
        try mlx_fc.putUint32(3, 1);
        try runGpuMutantSuiteFc(
            MlxCtx,
            allocator,
            &ctx,
            "mlx_gemm_nt",
            fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_fn,
            fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_msl,
            fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_math_mode,
            &mlx_fc,
            &outputs,
            &cases,
            .{ .a = a, .b = b, .y = y_mut.view },
            runMlx,
        );
        // Dropped-last-row mutant on M=40 (unaligned M < 64): `M - (c_row + int(tm))` -> `(M - 1) - (c_row + int(tm))`.
        {
            var mut_pso = try compileUniqueMutantPsoFc(
                allocator,
                &ctx,
                fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_fn,
                fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_msl,
                fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_math_mode,
                "const short sgp_sm = tnx_fc_mlx_align_m ? SM : short(metal::min(int(SM), M - (c_row + int(tm))));",
                "const short sgp_sm = tnx_fc_mlx_align_m ? SM : short(metal::min(int(SM), (M - 1) - (c_row + int(tm))));",
                &mlx_fc,
            );
            defer mut_pso.deinit();
            try y_mut.resetSentinel();
            try runMlx(&ctx, mut_pso, &mlx_fc, .{ .a = a, .b = b, .y = y_mut.view });
            try assertDropLastRowKilled(y_ref, y_mut, (M - 1) * N, N);
        }
        // Swapped-slot mutant (`a` <-> `b` on square 64x64x256 with distinct asymmetric operands).
        {
            const asq = try arena.allocTensor(&.{ 64, 256 }, .bfloat16);
            const bsq = try arena.allocTensor(&.{ 64, 256 }, .bfloat16);
            harness.fillDeterministicBf16(asq.hostSlice(u16).?, 0xD211, 0.4);
            harness.fillDeterministicBf16(bsq.hostSlice(u16).?, 0xD212, 0.3);
            const ysq_ref = try harness.allocGuardedTensor(&arena, &.{ 64, 64 }, .float32, false);
            const ysq_mut = try harness.allocGuardedTensor(&arena, &.{ 64, 64 }, .float32, true);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeMlxGemmNt(ctx.dev, &ctx.pipelines, &enc, .{ .a = asq, .b = bsq, .y = ysq_ref.view, .mma_dtype = .float32, .out_round = .bfloat16, .blocked = false });
                enc.end();
                _ = try cb.commitAndWait();
            }
            var mlx_sq_fc: qs.FnConstants = .{};
            try mlx_sq_fc.putBool(0, true);
            try mlx_sq_fc.putBool(1, false);
            try mlx_sq_fc.putBool(2, true);
            try mlx_sq_fc.putUint32(3, 1);
            const pso = try gg.common.compilePipelineFc(ctx.dev, &ctx.pipelines, .{
                .fn_name_z = fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_fn,
                .msl_source = fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_msl,
                .math_mode = fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_math_mode,
            }, &mlx_sq_fc);
            const facts: qs.op_contract.Facts(gg.mlx_gemm.MlxGemmArg) = .init(.{ .a = asq.facts(), .b = bsq.facts(), .y = ysq_mut.view.facts() });
            const tk = (try qs.op_contract.validate(&gg.mlx_gemm.MLX_GEMM_NT_CONTRACT, .metal, &facts, .{ .mma_dtype = .float32, .out_round = .bfloat16, .blocked = false })).ticket();
            const root = gg.graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_single.single;
            const p: gg.graphs.MlxGemmNtParams = .{ .m_rows = 64, .n_cols = 64, .k_dim = 256 };
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try enc.bindSpecializedPipeline(tk, pso, &mlx_sq_fc);
            try enc.setTensorReadOnly(bsq, comptime gg.common.bufSlot(root, "a"));
            try enc.setTensorReadOnly(asq, comptime gg.common.bufSlot(root, "b"));
            try enc.setTensor(ysq_mut.view, comptime gg.common.bufSlot(root, "y"));
            try enc.setValue(gg.graphs.MlxGemmNtParams, &p, comptime gg.common.paramsSlot(root));
            try enc.launchThreadgroups(tk, .{ 2, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try assertSwapSlotKilled(ysq_ref, ysq_mut);
        }
    }

    // Mutant Suite C: DecodedGatherGuCore (drop SwiGLU clip & drop pair weights)
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 2;
        const N: u32 = 128;
        const K: u32 = 128;
        const P: u32 = 64;
        const x = try arena.allocTensor(&.{ P, K }, .bfloat16);
        const wg = try arena.allocTensor(&.{ E, N, 2 * K }, .uint8);
        const wu = try arena.allocTensor(&.{ E, N, 2 * K }, .uint8);
        const offs = try arena.allocTensor(&.{E + 1}, .int32);
        const tiles = try arena.allocTensor(&.{E + 1}, .int32);
        const wts = try arena.allocTensor(&.{P}, .float32);
        const lim = try arena.allocTensor(&.{1}, .float32);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xD301, 1.2);
        harness.fillDeterministicF32(wts.hostSlice(f32).?, 0xD302, 0.9);
        lim.hostSlice(f32).?[0] = 0.25;
        offs.hostSlice(i32).?[0] = 0;
        offs.hostSlice(i32).?[1] = 32;
        offs.hostSlice(i32).?[2] = 64;
        tiles.hostSlice(i32).?[0] = 0;
        tiles.hostSlice(i32).?[1] = 1;
        tiles.hostSlice(i32).?[2] = 2;
        for ([_]qs.Tensor{ wg, wu }, 0..) |bank, bi| {
            const hs: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bank.hostSlice(u8).?));
            for (hs, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(@as(i32, @intCast((i *% 31 +% bi *% 17) % 101)) - 50)) * 0.01);
        }

        const out_ref = try harness.allocGuardedTensor(&arena, &.{ P, N }, .bfloat16, false);
        const out_mut = try harness.allocGuardedTensor(&arena, &.{ P, N }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeDecodedGatherGu(ctx.dev, &ctx.pipelines, &enc, .{ .x = x, .wg = wg, .wu = wu, .offs = offs, .tiles = tiles, .wts = wts, .lim = lim, .out = out_ref.view, .groups = 2 });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const DgCtx = struct { x: qs.Tensor, wg: qs.Tensor, wu: qs.Tensor, offs: qs.Tensor, tiles: qs.Tensor, wts: qs.Tensor, lim: qs.Tensor, out: qs.Tensor };
        const runDg = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, u: DgCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.decoded_gather.GuArg) = .init(.{
                    .x = u.x.facts(),
                    .wg = u.wg.facts(),
                    .wu = u.wu.facts(),
                    .offs = u.offs.facts(),
                    .tiles = u.tiles.facts(),
                    .wts = u.wts.facts(),
                    .lim = u.lim.facts(),
                    .out = u.out.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.decoded_gather.DECODED_GU_CONTRACT, .metal, &facts, {})).ticket();
                const root = gg.graphs.graph_gemm_gather_decoded_gu_f16u32_bf16.single;
                const p: gg.graphs.DecodedGatherParams = .{ .n_pairs = 64, .n_cols = 128, .k_dim = 128, .n_experts = 2, .row_bytes = 256 };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tk, pso);
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(u.wg, comptime gg.common.bufSlot(root, "wg"));
                try enc.setTensorReadOnly(u.wu, comptime gg.common.bufSlot(root, "wu"));
                try enc.setTensorReadOnly(u.offs, comptime gg.common.bufSlot(root, "offs"));
                try enc.setTensorReadOnly(u.tiles, comptime gg.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(u.wts, comptime gg.common.bufSlot(root, "wts"));
                try enc.setTensorReadOnly(u.lim, comptime gg.common.bufSlot(root, "lim"));
                try enc.setTensor(u.out, comptime gg.common.bufSlot(root, "out"));
                try enc.setValue(gg.graphs.DecodedGatherParams, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ 2, 2, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{.{ .name = "out", .v1 = out_ref, .v2 = out_mut }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "decoded_gu_drop_clip",
                    .site_class = .threshold,
                    .needle = "if (l > 0.0f) {",
                    .replacement = "if (l > 1e9f) {",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{
                    .name = "decoded_gu_drop_wts",
                    .site_class = .sign_or_scale,
                    .needle = "* v * wts[a0 + r]);",
                    .replacement = "* v * 1.0f);",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            DgCtx,
            allocator,
            &ctx,
            "decoded_gather_gu",
            fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_fn,
            fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_msl,
            fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_math_mode,
            &outputs,
            &cases,
            .{ .x = x, .wg = wg, .wu = wu, .offs = offs, .tiles = tiles, .wts = wts, .lim = lim, .out = out_mut.view },
            runDg,
        );
        // Dropped-last-row mutant in DecodedGatherGuCore (`live = min(64, offs[lo + 1] - m0)` -> `- 1`).
        {
            const mut_pso = try compileUniqueMutantPso(
                allocator,
                &ctx,
                fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_fn,
                fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_msl,
                fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_math_mode,
                "const int live = metal::min(64, offs[lo + 1] - m0);\n        const int a0 = metal::min(m0, P_rows - 64);\n        const int shift = m0 - a0;\n        const uint n0 = uint(QS_BLOCK_IDX_X()) * 64u;",
                "const int live = metal::min(64, offs[lo + 1] - m0 - 1);\n        const int a0 = metal::min(m0, P_rows - 64);\n        const int shift = m0 - a0;\n        const uint n0 = uint(QS_BLOCK_IDX_X()) * 64u;",
            );
            try out_mut.resetSentinel();
            try runDg(&ctx, mut_pso, .{ .x = x, .wg = wg, .wu = wu, .offs = offs, .tiles = tiles, .wts = wts, .lim = lim, .out = out_mut.view });
            try assertDropLastRowKilled(out_ref, out_mut, (P - E) * N, E * N);
        }
        // Swapped-slot mutant (`wg` <-> `wu` in DecodedGatherGuCore: SwiGLU(g, u) != SwiGLU(u, g)).
        {
            const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_fn,
                .msl_source = fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_msl,
                .math_mode = fusion_gen.gemm_gather_decoded_gu_f16u32_bf16_metal_math_mode,
            });
            try out_mut.resetSentinel();
            try runDg(&ctx, pso, .{ .x = x, .wg = wu, .wu = wg, .offs = offs, .tiles = tiles, .wts = wts, .lim = lim, .out = out_mut.view });
            try assertSwapSlotKilled(out_ref, out_mut);
        }
    }

    // Mutant Suite D: GatherQmmSegDbCore (NVFP4 expert gate scale bug & routed weight drop)
    {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 4;
        const M: u32 = 64;
        const N: u32 = 128;
        const K: u32 = 128;
        const x = try arena.allocTensor(&.{ M, 1, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ E, 2 * N, K / 8 }, .uint32);
        const sc = try arena.allocTensor(&.{ E, 2 * N, K / 16 }, .uint8);
        const idx = try arena.allocTensor(&.{M}, .uint32);
        const tiles = try arena.allocTensor(&.{ 32 * 4 }, .uint32);
        const tile_count = try arena.allocTensor(&.{1}, .uint32);
        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        const rw = try arena.allocTensor(&.{M}, .float32);
        const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xD401, 0.3);
        fillPackedWeights(w.hostSlice(u32).?, 0xD402);
        fillNvfp4FiniteScales(sc.hostSlice(u8).?, 0xD403);
        fillSortedCounts(idx.hostSlice(u32).?, &.{ 16, 16, 16, 16 });
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xD404, 0.9);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xD405, 0.9);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xD406, 0.7);
        @memset(dummy_f32.hostSlice(f32).?, 0.0);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = 64 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const y_ref = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, false);
        const y_mut = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeGatherQmmPaired(ctx.dev, &ctx.pipelines, &enc, .{
                .format = .{ .bits = 4, .group = 16, .mx = true },
                .x = x,
                .w = w,
                .scales = sc,
                .up_w = w,
                .up_scales = sc,
                .fused_bank = true,
                .tiles = tiles,
                .tile_count = tile_count,
                .epilogue = .{ .routed = .{ .rw = rw, .limit = 0.0 } },
                .expert_scales = .{ .gate = gsc, .up = usc },
                .y = y_ref.view,
                .dummy_f32 = dummy_f32,
                .override_plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 },
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const GqCtx = struct { x: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, tiles: qs.Tensor, tile_count: qs.Tensor, gsc: qs.Tensor, usc: qs.Tensor, rw: qs.Tensor, dummy_f32: qs.Tensor, y: qs.Tensor };
        const runGq = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, fc: *const qs.FnConstants, u: GqCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.gather_qmm.GatherPairedArg) = .init(.{
                    .x = u.x.facts(),
                    .w = u.w.facts(),
                    .scales = u.sc.facts(),
                    .biases = null,
                    .up_w = u.w.facts(),
                    .up_scales = u.sc.facts(),
                    .up_biases = null,
                    .tiles = u.tiles.facts(),
                    .tile_count = u.tile_count.facts(),
                    .rmap = null,
                    .sigtab = null,
                    .gsc = u.gsc.facts(),
                    .usc = u.usc.facts(),
                    .rw = u.rw.facts(),
                    .row_wt = null,
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.gather_qmm.GATHER_PAIRED_CONTRACT, .metal, &facts, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .fused_bank = true,
                    .epi_mode = 2,
                    .limit_u32 = @bitCast(@as(f32, 0.0)),
                    .override_plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 },
                })).ticket();
                const g = comptime gg.graphs.segDbGraph(.nvfp4, .db64, true);
                const root = g.single;
                const p: gg.graphs.GatherQmmPairedParams = .{
                    .nw = 256,
                    .k_dim = 128,
                    .up_off = 128,
                    .limit_u32 = @bitCast(@as(f32, 0.0)),
                };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(tk, pso, fc);
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(u.w, comptime gg.common.bufSlot(root, "w"));
                try enc.setTensorReadOnly(u.sc, comptime gg.common.bufSlot(root, "scales"));
                try enc.setTensorReadOnly(u.w, comptime gg.common.bufSlot(root, "up_w"));
                try enc.setTensorReadOnly(u.sc, comptime gg.common.bufSlot(root, "up_scales"));
                try enc.setTensorReadOnly(u.tiles, comptime gg.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(u.tile_count, comptime gg.common.bufSlot(root, "tile_count"));
                try enc.setTensorReadOnly(u.tiles, comptime gg.common.bufSlot(root, "rmap"));
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "sigtab"));
                try enc.setTensorReadOnly(u.gsc, comptime gg.common.bufSlot(root, "gsc"));
                try enc.setTensorReadOnly(u.usc, comptime gg.common.bufSlot(root, "usc"));
                try enc.setTensorReadOnly(u.rw, comptime gg.common.bufSlot(root, "rw"));
                try enc.setTensorReadOnly(u.dummy_f32, comptime gg.common.bufSlot(root, "row_wt"));
                try enc.setTensor(u.y, comptime gg.common.bufSlot(root, "y"));
                try enc.setValue(gg.graphs.GatherQmmPairedParams, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ 4, 32, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{.{ .name = "y", .v1 = y_ref, .v2 = y_mut }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "segdb_nvfp4_drop_gsc",
                    .site_class = .sign_or_scale,
                    .needle = "if ((esc_mask & 1u) != 0u) g = bfloat(g * gs);",
                    .replacement = "if ((esc_mask & 1u) != 0u) g = bfloat(g * bfloat(1.0f));",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{
                    .name = "segdb_nvfp4_drop_rw",
                    .site_class = .quantization,
                    .needle = "const float uw = uf * rw_r;",
                    .replacement = "const float uw = uf;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        var segdb_fc: qs.FnConstants = .{};
        try segdb_fc.putUint32(0, 0);
        try segdb_fc.putUint32(1, 4);
        try segdb_fc.putBool(2, false);
        try segdb_fc.putUint32(3, 2);
        try segdb_fc.putUint32(4, 3);
        try segdb_fc.putBool(5, false);
        try runGpuMutantSuiteFc(
            GqCtx,
            allocator,
            &ctx,
            "gather_qmm_segdb_nvfp4",
            fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_fn,
            fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_msl,
            fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_math_mode,
            &segdb_fc,
            &outputs,
            &cases,
            .{ .x = x, .w = w, .sc = sc, .tiles = tiles, .tile_count = tile_count, .gsc = gsc, .usc = usc, .rw = rw, .dummy_f32 = dummy_f32, .y = y_mut.view },
            runGq,
        );
        // SegDb dropped-last-row mutant: `tile_rows - m0` -> `(tile_rows - 1) - m0`.
        {
            var mut_pso = try compileUniqueMutantPsoFc(
                allocator,
                &ctx,
                fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_fn,
                fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_msl,
                fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_math_mode,
                "const int rows = metal::min(int(kSM), tile_rows - m0);",
                "const int rows = metal::min(int(kSM), (tile_rows - 1) - m0);",
                &segdb_fc,
            );
            defer mut_pso.deinit();
            try y_mut.resetSentinel();
            try runGq(&ctx, mut_pso, &segdb_fc, .{ .x = x, .w = w, .sc = sc, .tiles = tiles, .tile_count = tile_count, .gsc = gsc, .usc = usc, .rw = rw, .dummy_f32 = dummy_f32, .y = y_mut.view });
            try assertDropLastRowKilled(y_ref, y_mut, (M - E) * N, E * N);
        }
        // SegDb swapped-slot mutant (`w`/`scales` <-> `up_w`/`up_scales` on split banks: SwiGLU(g, u) != SwiGLU(u, g)).
        {
            const w_g = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
            const sc_g = try arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
            const w_u = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
            const sc_u = try arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
            fillPackedWeights(w_g.hostSlice(u32).?, 0xD451);
            fillNvfp4FiniteScales(sc_g.hostSlice(u8).?, 0xD452);
            fillPackedWeights(w_u.hostSlice(u32).?, 0xD453);
            fillNvfp4FiniteScales(sc_u.hostSlice(u8).?, 0xD454);
            const ys_ref = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, false);
            const ys_mut = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, true);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeGatherQmmPaired(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = x,
                    .w = w_g,
                    .scales = sc_g,
                    .up_w = w_u,
                    .up_scales = sc_u,
                    .fused_bank = false,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .epilogue = .{ .routed = .{ .rw = rw, .limit = 0.0 } },
                    .expert_scales = .{ .gate = gsc, .up = usc },
                    .y = ys_ref.view,
                    .dummy_f32 = dummy_f32,
                    .override_plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 },
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeGatherQmmPaired(ctx.dev, &ctx.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = x,
                    .w = w_u,
                    .scales = sc_u,
                    .up_w = w_g,
                    .up_scales = sc_g,
                    .fused_bank = false,
                    .tiles = tiles,
                    .tile_count = tile_count,
                    .epilogue = .{ .routed = .{ .rw = rw, .limit = 0.0 } },
                    .expert_scales = .{ .gate = gsc, .up = usc },
                    .y = ys_mut.view,
                    .dummy_f32 = dummy_f32,
                    .override_plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 },
                });
                enc.end();
                _ = try cb.commitAndWait();
            }
            try assertSwapSlotKilled(ys_ref, ys_mut);
        }
    }

    // Mutant Suite E: GatherQmmTileScanCore (dropped last row & wrong tile stride)
    {
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();
        const M: u32 = 170;
        const E: u32 = 4;
        const BM: u32 = 32;
        const counts = [_]u32{ 50, 0, 75, 45 };
        const idx = try arena.allocTensor(&.{M}, .uint32);
        fillSortedCounts(idx.hostSlice(u32).?, &counts);
        const max_tiles: u32 = comptime gg.gather_qmm.maxTilesFor(M, E, BM);
        const t_ref = try harness.allocGuardedTensor(&arena, &.{@intCast(max_tiles * 4)}, .uint32, false);
        const c_ref = try harness.allocGuardedTensor(&arena, &.{1}, .uint32, false);
        const t_mut = try harness.allocGuardedTensor(&arena, &.{@intCast(max_tiles * 4)}, .uint32, true);
        const c_mut = try harness.allocGuardedTensor(&arena, &.{1}, .uint32, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = t_ref.view, .tile_count = c_ref.view, .n_experts = E, .bm = BM });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const n_written: usize = @as(usize, c_ref.view.hostSlice(u32).?[0]) * 4;
        const ScanCtx = struct { idx: qs.Tensor, tiles: qs.Tensor, tile_count: qs.Tensor };
        const runScan = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, u: ScanCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.gather_qmm.TileScanArg) = .init(.{
                    .idx = u.idx.facts(),
                    .tiles = u.tiles.facts(),
                    .tile_count = u.tile_count.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.gather_qmm.TILE_SCAN_CONTRACT, .metal, &facts, .{ .n_experts = E, .bm = BM })).ticket();
                const root = gg.graphs.graph_gemm_gather_qmm_tile_scan.single;
                const p: gg.graphs.GatherQmmTileScanParams = .{ .m_rows = M, .n_experts = E, .max_tiles = max_tiles, .bm = BM };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tk, pso);
                try enc.setTensorReadOnly(u.idx, comptime gg.common.bufSlot(root, "idx"));
                try enc.setTensor(u.tiles, comptime gg.common.bufSlot(root, "tiles"));
                try enc.setTensor(u.tile_count, comptime gg.common.bufSlot(root, "tile_count"));
                try enc.setValue(gg.graphs.GatherQmmTileScanParams, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{
            .{ .name = "tiles", .v1 = t_ref, .v2 = t_mut, .written_elems = n_written },
            .{ .name = "tile_count", .v1 = c_ref, .v2 = c_mut },
        };
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "tile_scan_drop_last_row",
                    .site_class = .bounds,
                    .needle = "cnt = (end > start) ? (end - start) : 0u;",
                    .replacement = "cnt = (end > start + 1u) ? (end - start - 1u) : 0u;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        try harness.runGpuMutantSuite(
            ScanCtx,
            allocator,
            &ctx,
            "gather_qmm_tile_scan",
            fusion_gen.gemm_gather_qmm_tile_scan_metal_fn,
            fusion_gen.gemm_gather_qmm_tile_scan_metal_msl,
            fusion_gen.gemm_gather_qmm_tile_scan_metal_math_mode,
            &outputs,
            &cases,
            .{ .idx = idx, .tiles = t_mut.view, .tile_count = c_mut.view },
            runScan,
        );
    }

    // Mutant Suite F: GatherQmmStagedCore (paired NVFP4 math, dropped last row, swapped gate/up slots)
    {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 4;
        const M: u32 = 160;
        const N: u32 = 128;
        const K: u32 = 128;
        const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
        const x = try arena.allocTensor(&.{ M, 1, K }, .bfloat16);
        const w_g = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
        const sc_g = try arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
        const w_u = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
        const sc_u = try arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
        const idx = try arena.allocTensor(&.{M}, .uint32);
        const max_tiles: u32 = comptime gg.gather_qmm.maxTilesFor(M, E, tile.bm);
        const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const tile_count = try arena.allocTensor(&.{1}, .uint32);
        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        const rw = try arena.allocTensor(&.{M}, .float32);
        const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xD601, 0.35);
        fillPackedWeights(w_g.hostSlice(u32).?, 0xD602);
        fillNvfp4FiniteScales(sc_g.hostSlice(u8).?, 0xD603);
        // Pin e4m3 subnormal scale code 0x01 (2^-9) into gate scales so the subnormal mutant is exercised.
        @memset(sc_g.hostSlice(u8).?[0 .. N * (K / 16)], 0x01);
        fillPackedWeights(w_u.hostSlice(u32).?, 0xD604);
        fillNvfp4FiniteScales(sc_u.hostSlice(u8).?, 0xD605);
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xD606, 0.85);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xD607, 0.85);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xD608, 0.55);
        @memset(dummy_f32.hostSlice(f32).?, 0.0);
        const counts = [_]u32{ 40, 40, 40, 40 };
        fillSortedCounts(idx.hostSlice(u32).?, &counts);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = tile.bm });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const y_ref = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, false);
        const y_mut = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeGatherQmmStagedPaired(ctx.dev, &ctx.pipelines, &enc, .{
                .format = .{ .bits = 4, .group = 16, .mx = true },
                .x = x,
                .w = w_g,
                .scales = sc_g,
                .up_w = w_u,
                .up_scales = sc_u,
                .fused_bank = false,
                .tiles = tiles,
                .tile_count = tile_count,
                .epilogue = .{ .routed = .{ .rw = rw, .limit = 7.0 } },
                .expert_scales = .{ .gate = gsc, .up = usc },
                .y = y_ref.view,
                .dummy_f32 = dummy_f32,
                .override_tile = tile,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const StgCtx = struct { x: qs.Tensor, w_g: qs.Tensor, sc_g: qs.Tensor, w_u: qs.Tensor, sc_u: qs.Tensor, tiles: qs.Tensor, tile_count: qs.Tensor, gsc: qs.Tensor, usc: qs.Tensor, rw: qs.Tensor, dummy_f32: qs.Tensor, y: qs.Tensor };
        const runStg = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, fc: *const qs.FnConstants, u: StgCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.gather_qmm.StagedPairedArg) = .init(.{
                    .x = u.x.facts(),
                    .w = u.w_g.facts(),
                    .scales = u.sc_g.facts(),
                    .up_w = u.w_u.facts(),
                    .up_scales = u.sc_u.facts(),
                    .tiles = u.tiles.facts(),
                    .tile_count = u.tile_count.facts(),
                    .rmap = null,
                    .sigtab = null,
                    .gsc = u.gsc.facts(),
                    .usc = u.usc.facts(),
                    .rw = u.rw.facts(),
                    .row_wt = null,
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.gather_qmm.STAGED_PAIRED_CONTRACT, .metal, &facts, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .fused_bank = false,
                    .epi_mode = 2,
                    .limit_u32 = @bitCast(@as(f32, 7.0)),
                    .override_tile = tile,
                })).ticket();
                const g = comptime gg.graphs.stagedGraph(.nvfp4, 0, true);
                const root = g.single;
                const cols = (2 * N) / tile.bn;
                const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                const p: gg.graphs.GatherQmmStagedPairedParams = .{
                    .up_off = 0,
                    .limit_u32 = @bitCast(@as(f32, 7.0)),
                };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(tk, pso, fc);
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(u.w_g, comptime gg.common.bufSlot(root, "w"));
                try enc.setTensorReadOnly(u.sc_g, comptime gg.common.bufSlot(root, "scales"));
                try enc.setTensorReadOnly(u.w_u, comptime gg.common.bufSlot(root, "up_w"));
                try enc.setTensorReadOnly(u.sc_u, comptime gg.common.bufSlot(root, "up_scales"));
                try enc.setTensorReadOnly(u.tiles, comptime gg.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(u.tile_count, comptime gg.common.bufSlot(root, "tile_count"));
                try enc.setTensorReadOnly(u.tiles, comptime gg.common.bufSlot(root, "rmap"));
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "sigtab"));
                try enc.setTensorReadOnly(u.gsc, comptime gg.common.bufSlot(root, "gsc"));
                try enc.setTensorReadOnly(u.usc, comptime gg.common.bufSlot(root, "usc"));
                try enc.setTensorReadOnly(u.rw, comptime gg.common.bufSlot(root, "rw"));
                try enc.setTensorReadOnly(u.dummy_f32, comptime gg.common.bufSlot(root, "row_wt"));
                try enc.setTensor(u.y, comptime gg.common.bufSlot(root, "y"));
                try enc.setValue(gg.graphs.GatherQmmStagedPairedParams, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ tile.gx, grid_y, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{.{ .name = "y", .v1 = y_ref, .v2 = y_mut }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "staged_nvfp4_drop_gsc",
                    .site_class = .sign_or_scale,
                    .needle = "if ((esc_mask & 1u) != 0u) g = bfloat(g * gs);",
                    .replacement = "if ((esc_mask & 1u) != 0u) g = bfloat(g * bfloat(1.0f));",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{
                    .name = "staged_nvfp4_drop_rw",
                    .site_class = .rounding,
                    .needle = "const float uw = uf * rw_r;",
                    .replacement = "const float uw = uf;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
            .{
                .patch = .{
                    .name = "staged_nvfp4_e4m3_subnormal_2m11",
                    .site_class = .quantization,
                    .needle = "return float(as_type<half>(ushort((v << 7) | (((v + 1u) >> 7) << 14) | ((b & 0x80u) << 8)))) * 256.0f;",
                    .replacement = "const float r = float(as_type<half>(ushort((v << 7) | (((v + 1u) >> 7) << 14) | ((b & 0x80u) << 8)))) * 256.0f; return (v > 0u && v < 8u) ? (r * 0.25f) : r;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        var stg_fc: qs.FnConstants = .{};
        try stg_fc.putInt32(6, @intCast(2 * N));
        try stg_fc.putInt32(7, @intCast(K));
        try stg_fc.putUint32(8, tile.gx);
        try stg_fc.putBool(9, false);
        try stg_fc.putUint32(11, 2);
        try stg_fc.putUint32(12, 3);
        try stg_fc.putBool(13, false);
        try runGpuMutantSuiteFc(
            StgCtx,
            allocator,
            &ctx,
            "gather_qmm_staged_nvfp4",
            fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_fn,
            fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_msl,
            fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_math_mode,
            &stg_fc,
            &outputs,
            &cases,
            .{ .x = x, .w_g = w_g, .sc_g = sc_g, .w_u = w_u, .sc_u = sc_u, .tiles = tiles, .tile_count = tile_count, .gsc = gsc, .usc = usc, .rw = rw, .dummy_f32 = dummy_f32, .y = y_mut.view },
            runStg,
        );
        // Staged dropped-last-row mutant: `metal::min(SM, tile_rows - m0)` -> `metal::min(SM, (tile_rows - 1) - m0)`.
        {
            var mut_pso = try compileUniqueMutantPsoFc(
                allocator,
                &ctx,
                fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_fn,
                fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_msl,
                fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_math_mode,
                "const int rows = metal::min(SM, tile_rows - m0);",
                "const int rows = metal::min(SM, (tile_rows - 1) - m0);",
                &stg_fc,
            );
            defer mut_pso.deinit();
            try y_mut.resetSentinel();
            try runStg(&ctx, mut_pso, &stg_fc, .{ .x = x, .w_g = w_g, .sc_g = sc_g, .w_u = w_u, .sc_u = sc_u, .tiles = tiles, .tile_count = tile_count, .gsc = gsc, .usc = usc, .rw = rw, .dummy_f32 = dummy_f32, .y = y_mut.view });
            try assertDropLastRowKilled(y_ref, y_mut, (M - E) * N, E * N);
        }
        // Staged swapped-slot mutant (`w`/`scales` <-> `up_w`/`up_scales`).
        {
            const pso = try gg.common.compilePipelineFc(ctx.dev, &ctx.pipelines, .{
                .fn_name_z = fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_fn,
                .msl_source = fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_msl,
                .math_mode = fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired_metal_math_mode,
            }, &stg_fc);
            try y_mut.resetSentinel();
            try runStg(&ctx, pso, &stg_fc, .{ .x = x, .w_g = w_u, .sc_g = sc_u, .w_u = w_g, .sc_u = sc_g, .tiles = tiles, .tile_count = tile_count, .gsc = gsc, .usc = usc, .rw = rw, .dummy_f32 = dummy_f32, .y = y_mut.view });
            try assertSwapSlotKilled(y_ref, y_mut);
        }
    }

    // Mutant Suite G: GatherQmmStagedCore Scatter (wrong top-k ridx slot & dropped last row)
    {
        var arena = try ctx.createArena(16 * 1024 * 1024);
        defer arena.deinit();
        const TOKENS: u32 = 40;
        const TOPK: u32 = 4;
        const M: u32 = TOKENS * TOPK;
        const E: u32 = 4;
        const N: u32 = 128;
        const K: u32 = 128;
        const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
        var idx_h: [M]u32 = undefined;
        var rmap_h: [M]u32 = undefined;
        var ridx_h: [TOKENS * TOPK]u32 = undefined;
        for (0..TOKENS) |tok| {
            for (0..TOPK) |k_slot| {
                ridx_h[tok * TOPK + k_slot] = @intCast((tok + k_slot) % E);
            }
        }
        var slot: usize = 0;
        for (0..E) |ex| {
            for (0..TOKENS) |tok| {
                idx_h[slot] = @intCast(ex);
                rmap_h[slot] = @intCast(tok);
                slot += 1;
            }
        }
        const x = try arena.allocTensor(&.{ M, 1, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
        const sc = try arena.allocTensor(&.{ E, N, K / 16 }, .uint8);
        const idx = try arena.allocTensor(&.{M}, .uint32);
        const rmap = try arena.allocTensor(&.{M}, .uint32);
        const ridx = try arena.allocTensor(&.{M}, .uint32);
        const max_tiles: u32 = comptime gg.gather_qmm.maxTilesFor(M, E, tile.bm);
        const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const tile_count = try arena.allocTensor(&.{1}, .uint32);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xD701, 0.35);
        fillPackedWeights(w.hostSlice(u32).?, 0xD702);
        fillNvfp4FiniteScales(sc.hostSlice(u8).?, 0xD703);
        @memcpy(idx.hostSlice(u32).?, &idx_h);
        @memcpy(rmap.hostSlice(u32).?, &rmap_h);
        @memcpy(ridx.hostSlice(u32).?, &ridx_h);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = tile.bm });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const y_ref = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, false);
        const y_mut = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, true);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                .format = .{ .bits = 4, .group = 16, .mx = true },
                .x = x,
                .w = w,
                .scales = sc,
                .tiles = tiles,
                .tile_count = tile_count,
                .scatter = .{ .rows = rmap, .ridx = ridx, .k = TOPK },
                .y = y_ref.view,
                .override_tile = tile,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }
        const ScatCtx = struct { x: qs.Tensor, w: qs.Tensor, sc: qs.Tensor, tiles: qs.Tensor, tile_count: qs.Tensor, rmap: qs.Tensor, ridx: qs.Tensor, y: qs.Tensor };
        const runScat = struct {
            fn f(c: *qs.Context, pso: qs.Pipeline, fc: *const qs.FnConstants, u: ScatCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.gather_qmm.StagedPlainArg) = .init(.{
                    .x = u.x.facts(),
                    .w = u.w.facts(),
                    .scales = u.sc.facts(),
                    .tiles = u.tiles.facts(),
                    .tile_count = u.tile_count.facts(),
                    .rmap = u.rmap.facts(),
                    .ridx = u.ridx.facts(),
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.gather_qmm.STAGED_PLAIN_CONTRACT, .metal, &facts, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .scat_k = TOPK,
                    .override_tile = tile,
                })).ticket();
                const g = comptime gg.graphs.stagedGraph(.nvfp4, 0, false);
                const root = g.single;
                const cols = N / tile.bn;
                const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                const p: gg.graphs.GatherQmmStagedPlainParams = .{ .qs__empty = 0 };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindSpecializedPipeline(tk, pso, fc);
                try enc.setTensorReadOnly(u.x, comptime gg.common.bufSlot(root, "x"));
                try enc.setTensorReadOnly(u.w, comptime gg.common.bufSlot(root, "w"));
                try enc.setTensorReadOnly(u.sc, comptime gg.common.bufSlot(root, "scales"));
                try enc.setTensorReadOnly(u.tiles, comptime gg.common.bufSlot(root, "tiles"));
                try enc.setTensorReadOnly(u.tile_count, comptime gg.common.bufSlot(root, "tile_count"));
                try enc.setTensorReadOnly(u.rmap, comptime gg.common.bufSlot(root, "rmap"));
                try enc.setTensorReadOnly(u.ridx, comptime gg.common.bufSlot(root, "ridx"));
                try enc.setTensor(u.y, comptime gg.common.bufSlot(root, "y"));
                try enc.setValue(gg.graphs.GatherQmmStagedPlainParams, &p, comptime gg.common.paramsSlot(root));
                try enc.launchThreadgroups(tk, .{ tile.gx, grid_y, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
        }.f;
        const outputs = [_]harness.OutputPair{.{ .name = "y", .v1 = y_ref, .v2 = y_mut }};
        const cases = [_]harness.MutantExpectation{
            .{
                .patch = .{
                    .name = "scatter_wrong_ridx_slot",
                    .site_class = .indexing,
                    .needle = "const int r = int(I) * 16 + int(xy.y);\n                    if (r < rows) {\n                        const uint tok = rmap[base + r];\n                        uint j = 0u;\n                        for (uint kk = 0u; kk < scat_k; kk++) {\n                            if (ridx[tok * scat_k + kk] == expert) j = kk;",
                    .replacement = "const int r = int(I) * 16 + int(xy.y);\n                    if (r < rows) {\n                        const uint tok = rmap[base + r];\n                        uint j = 0u;\n                        for (uint kk = 0u; kk < scat_k; kk++) {\n                            if (ridx[tok * scat_k + kk] == expert) j = (kk + 1u) % scat_k;",
                },
                .killed_outputs = &.{.{ .output_idx = 0, .min_kills = 1 }},
            },
        };
        var scat_fc: qs.FnConstants = .{};
        try scat_fc.putInt32(6, @intCast(N));
        try scat_fc.putInt32(7, @intCast(K));
        try scat_fc.putUint32(8, tile.gx);
        try scat_fc.putBool(9, false);
        try scat_fc.putUint32(10, TOPK);
        try runGpuMutantSuiteFc(
            ScatCtx,
            allocator,
            &ctx,
            "gather_qmm_staged_scatter",
            fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_plain_metal_fn,
            fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_plain_metal_msl,
            fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_plain_metal_math_mode,
            &scat_fc,
            &outputs,
            &cases,
            .{ .x = x, .w = w, .sc = sc, .tiles = tiles, .tile_count = tile_count, .rmap = rmap, .ridx = ridx, .y = y_mut.view },
            runScat,
        );
        // Scatter dropped-last-row mutant (`Half 1: if (r < rows)` -> `if (r + 1 < rows)`).
        {
            var mut_pso = try compileUniqueMutantPsoFc(
                allocator,
                &ctx,
                fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_plain_metal_fn,
                fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_plain_metal_msl,
                fusion_gen.gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_plain_metal_math_mode,
                "const int r = int(I) * 16 + 8 + int(xy.y);\n                    if (r < rows) {",
                "const int r = int(I) * 16 + 8 + int(xy.y);\n                    if (r + 1 < rows) {",
                &scat_fc,
            );
            defer mut_pso.deinit();
            try y_mut.resetSentinel();
            try runScat(&ctx, mut_pso, &scat_fc, .{ .x = x, .w = w, .sc = sc, .tiles = tiles, .tile_count = tile_count, .rmap = rmap, .ridx = ridx, .y = y_mut.view });
            try assertDropLastRowKilled(y_ref, y_mut, (M - 2 * E) * N, 2 * E * N);
        }
    }

    std.debug.print("[PKG-C] 5/5 compiled GPU mutants (24/24: math + e4m3 subnormal + dropped-last-row + swapped-slot across all 4 families + TileScan/SegDb/Staged/Scatter): PASS\n", .{});
}

// ============================================================================
// 6. Standard Microbench Speed Gate vs Verbatim v1 Metal (`-Dmicrobench=<dir>`)
// ============================================================================

test "gpu-pkg-c-gate: standard per-row speed gate vs verbatim v1 across all 4 Package C sub-families" {
    try harness.initSpeedGate();
    var speed_done = false;
    defer if (!speed_done) harness.unwindSpeedGate();

    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const v1_mlx_hdr = try buildV1MlxSteelHeader(allocator);
    defer allocator.free(v1_mlx_hdr);
    const v1_nax_hdr = try buildV1Fp4Header(allocator);
    defer allocator.free(v1_nax_hdr);
    const v1_mapped_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ v1_nax_hdr, v1_gqmm_mapped_hdr_metal });
    defer allocator.free(v1_mapped_hdr);
    const v1_staged_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 0\n{s}\n", .{ v1_mapped_hdr, v1_gqmm_staged_hdr_metal });
    defer allocator.free(v1_staged_hdr);

    var gate: harness.SpeedGate = .{};

    // Rows 1-2: NarrowGemmN32 — decode (L=1, K=5120, bf16) & prefill (L=2048, K=5120, f32)
    {
        const NarrowRow = struct { name: []const u8, l: u32, k: u32, ot: qs.DType };
        const narrow_rows = [_]NarrowRow{
            .{ .name = "narrow_n32_decode_L1_K5120_bf16", .l = 1, .k = 5120, .ot = .bfloat16 },
            .{ .name = "narrow_n32_prefill_L2048_K5120_f32", .l = 2048, .k = 5120, .ot = .float32 },
        };
        for (narrow_rows, 0..) |nr, nri| {
            var arena = try ctx.createArena(64 * 1024 * 1024);
            defer arena.deinit();
            const x = try arena.allocTensor(&.{ @intCast(nr.l), @intCast(nr.k) }, .bfloat16);
            const w = try arena.allocTensor(&.{ 32, @intCast(nr.k) }, .bfloat16);
            const y_shared = try arena.allocTensor(&.{ @intCast(nr.l), 32 }, nr.ot);
            harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xE101 +% nri * 10, 0.4);
            harness.fillDeterministicBf16(w.hostSlice(u16).?, 0xE102 +% nri * 10, 0.25);

            const ins = [_]qs.Tensor{ x, w };
            const outs = [_]qs.Tensor{y_shared};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "OT", .value = .{ .dtype = nr.ot } },
                .{ .name = "KD", .value = .{ .int = @intCast(nr.k) } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_gemm_n32_v1_bench",
                .input_names = &.{ "x", "w" },
                .output_names = &.{"y"},
                .source = v1_gemm_n32_metal,
                .header = v1_mpp_metal,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const gy = (nr.l + 15) / 16;
            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                gy: u32,
                x: qs.Tensor,
                w: qs.Tensor,
                y: qs.Tensor,
            };
            var rc: Ctx = .{ .qs_ctx = &ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .gy = gy, .x = x, .w = w, .y = y_shared };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ 1, s.gy, 1 }, .{ 256, 1, 1 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeNarrowGemmN32(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{ .x = s.x, .w = s.w, .y = s.y });
                }
            }.f;
            const parity = [_]harness.ParityBuffer{harness.parityBuffer("y", y_shared)};
            const row_cfg: harness.GateConfig = if (nr.l == 1)
                .{ .rounds = 15, .min_cb_ns = 2_000_000.0 }
            else
                .{};
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, nr.name, &rc, encOld, encNew, &parity, row_cfg);
        }
    }

    // Rows 3-5: MlxGemmNt — DeepSeek-V4.1 router single/blk (40x384x5120, 200x384x5120 f32) & wo_a (256x1024x4096 bf16)
    {
        const MlxRow = struct {
            name: []const u8,
            m: u32,
            n: u32,
            k: u32,
            ta: qs.DType,
            tb: qs.DType,
            mma: qs.DType,
            out_r: qs.DType,
            blocked: bool,
        };
        const mlx_rows = [_]MlxRow{
            .{ .name = "mlx_gemm_router_40x384x5120_f32_single", .m = 40, .n = 384, .k = 5120, .ta = .float32, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = false },
            .{ .name = "mlx_gemm_router_200x384x5120_f32_blk", .m = 200, .n = 384, .k = 5120, .ta = .float32, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = true },
            .{ .name = "mlx_gemm_woa_256x1024x4096_bf16_single", .m = 256, .n = 1024, .k = 4096, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = false },
        };
        for (mlx_rows, 0..) |mr, mri| {
            var arena = try ctx.createArena(64 * 1024 * 1024);
            defer arena.deinit();
            const a = try arena.allocTensor(&.{ @intCast(mr.m), @intCast(mr.k) }, mr.ta);
            const b = try arena.allocTensor(&.{ @intCast(mr.n), @intCast(mr.k) }, mr.tb);
            const y_shared = try arena.allocTensor(&.{ @intCast(mr.m), @intCast(mr.n) }, .float32);
            if (mr.ta == .float32) {
                harness.fillDeterministicF32(a.hostSlice(f32).?, 0xE201 +% mri * 10, 0.35);
                harness.fillDeterministicF32(b.hostSlice(f32).?, 0xE202 +% mri * 10, 0.25);
            } else {
                harness.fillDeterministicBf16(a.hostSlice(u16).?, 0xE201 +% mri * 10, 0.35);
                harness.fillDeterministicBf16(b.hostSlice(u16).?, 0xE202 +% mri * 10, 0.25);
            }

            const ins = [_]qs.Tensor{ a, b };
            const outs = [_]qs.Tensor{y_shared};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = mr.mma } },
                .{ .name = "TA", .value = .{ .dtype = mr.ta } },
                .{ .name = "TB", .value = .{ .dtype = mr.tb } },
                .{ .name = "OUT_R", .value = .{ .dtype = mr.out_r } },
                .{ .name = "BM", .value = .{ .int = 64 } },
                .{ .name = "BN", .value = .{ .int = 128 } },
                .{ .name = "BK", .value = .{ .int = 256 } },
                .{ .name = "WM", .value = .{ .int = 2 } },
                .{ .name = "WN", .value = .{ .int = 4 } },
                .{ .name = "SWZ", .value = .{ .int = 1 } },
                .{ .name = "AM", .value = .{ .int = @intFromBool(mr.m % 64 == 0) } },
                .{ .name = "AN", .value = .{ .int = @intFromBool(mr.n % 128 == 0) } },
                .{ .name = "AK", .value = .{ .int = @intFromBool(mr.k % 256 == 0) } },
                .{ .name = "KBLK", .value = .{ .int = @intFromBool(mr.blocked) } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_mlx_gemm_nt_v1_bench",
                .input_names = &.{ "a", "b" },
                .output_names = &.{"y"},
                .source = v1_mlx_gemm_nt_metal,
                .header = v1_mlx_hdr,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const tiles_m = (mr.m + 63) / 64;
            const tiles_n = (mr.n + 127) / 128;
            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                gx: u32,
                gy: u32,
                a: qs.Tensor,
                b: qs.Tensor,
                y: qs.Tensor,
                mma: qs.DType,
                out_r: qs.DType,
                blocked: bool,
            };
            var rc: Ctx = .{
                .qs_ctx = &ctx,
                .v1 = &v1,
                .ins = &ins,
                .outs = &outs,
                .gx = tiles_n * 2,
                .gy = (tiles_m + 1) / 2,
                .a = a,
                .b = b,
                .y = y_shared,
                .mma = mr.mma,
                .out_r = mr.out_r,
                .blocked = mr.blocked,
            };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ s.gx, s.gy, 1 }, .{ 32, 4, 2 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeMlxGemmNt(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{
                        .a = s.a,
                        .b = s.b,
                        .y = s.y,
                        .mma_dtype = s.mma,
                        .out_round = s.out_r,
                        .blocked = s.blocked,
                    });
                }
            }.f;
            const parity = [_]harness.ParityBuffer{harness.parityBuffer("y", y_shared)};
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, mr.name, &rc, encOld, encNew, &parity, .{});
        }
    }

    // Rows 6-7: DecodedGather plain & GU (E=8, N=512, K=512, P=512, bf16)
    {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 8;
        const N: u32 = 512;
        const K: u32 = 512;
        const P: u32 = 512;
        const x = try arena.allocTensor(&.{ P, K }, .bfloat16);
        const wg = try arena.allocTensor(&.{ E, N, 2 * K }, .uint8);
        const wu = try arena.allocTensor(&.{ E, N, 2 * K }, .uint8);
        const offs = try arena.allocTensor(&.{E + 1}, .int32);
        const tiles = try arena.allocTensor(&.{E + 1}, .int32);
        const wts = try arena.allocTensor(&.{P}, .float32);
        const lim = try arena.allocTensor(&.{1}, .float32);
        const y_shared = try arena.allocTensor(&.{ P, N }, .bfloat16);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xE301, 0.4);
        harness.fillDeterministicF32(wts.hostSlice(f32).?, 0xE302, 0.8);
        lim.hostSlice(f32).?[0] = 7.0;
        for (0..E + 1) |i| {
            offs.hostSlice(i32).?[i] = @intCast(i * 64);
            tiles.hostSlice(i32).?[i] = @intCast(i);
        }
        for ([_]qs.Tensor{ wg, wu }, 0..) |bank, bi| {
            const hs: []u16 = @alignCast(std.mem.bytesAsSlice(u16, bank.hostSlice(u8).?));
            for (hs, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(@as(i32, @intCast((i *% 29 +% bi *% 13) % 97)) - 48)) * 0.002);
        }

        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = K } },
            .{ .name = "N", .value = .{ .int = N } },
            .{ .name = "E", .value = .{ .int = E } },
            .{ .name = "ROWB", .value = .{ .int = 2 * K } },
        };

        // Row 6: DecodedGather plain
        {
            const ins = [_]qs.Tensor{ x, wg, offs, tiles };
            const outs = [_]qs.Tensor{y_shared};
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_v1_decoded_plain_bench",
                .input_names = &.{ "x", "w", "offs", "tiles" },
                .output_names = &.{"out"},
                .source = V1_DECODED_BUF ++ v1_gather_nax_metal,
                .header = V1_DECODED_HEADER,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                x: qs.Tensor,
                wg: qs.Tensor,
                offs: qs.Tensor,
                tiles: qs.Tensor,
                y: qs.Tensor,
            };
            var rc: Ctx = .{ .qs_ctx = &ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .x = x, .wg = wg, .offs = offs, .tiles = tiles, .y = y_shared };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ N / 128, E, 1 }, .{ 128, 1, 1 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeDecodedGather(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{ .x = s.x, .w = s.wg, .offs = s.offs, .tiles = s.tiles, .out = s.y, .groups = E });
                }
            }.f;
            const parity = [_]harness.ParityBuffer{harness.parityBuffer("y", y_shared)};
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, "decoded_gather_plain_E8_P512_512x512", &rc, encOld, encNew, &parity, .{});
        }

        // Row 7: DecodedGather GU
        {
            const ins = [_]qs.Tensor{ x, wg, wu, offs, tiles, wts, lim };
            const outs = [_]qs.Tensor{y_shared};
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "tnx_v1_decoded_gu_bench",
                .input_names = &.{ "x", "wg", "wu", "offs", "tiles", "wts", "lim" },
                .output_names = &.{"out"},
                .source = V1_DECODED_BUF ++ v1_gather_nax_gu_metal,
                .header = V1_DECODED_HEADER,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                x: qs.Tensor,
                wg: qs.Tensor,
                wu: qs.Tensor,
                offs: qs.Tensor,
                tiles: qs.Tensor,
                wts: qs.Tensor,
                lim: qs.Tensor,
                y: qs.Tensor,
            };
            var rc: Ctx = .{ .qs_ctx = &ctx, .v1 = &v1, .ins = &ins, .outs = &outs, .x = x, .wg = wg, .wu = wu, .offs = offs, .tiles = tiles, .wts = wts, .lim = lim, .y = y_shared };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ N / 64, E, 1 }, .{ 128, 1, 1 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeDecodedGatherGu(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{ .x = s.x, .wg = s.wg, .wu = s.wu, .offs = s.offs, .tiles = s.tiles, .wts = s.wts, .lim = s.lim, .out = s.y, .groups = E });
                }
            }.f;
            const parity = [_]harness.ParityBuffer{harness.parityBuffer("y", y_shared)};
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, "decoded_gather_gu_E8_P512_512x512", &rc, encOld, encNew, &parity, .{});
        }
    }

    // Row 8: GatherQmm TileScan (M=2048, E=128, bm=64)
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const M: u32 = 2048;
        const E: u32 = 128;
        const BM: u32 = 64;
        const max_tiles: u32 = comptime gg.gather_qmm.maxTilesFor(M, E, BM);
        const idx = try arena.allocTensor(&.{M}, .uint32);
        for (0..M) |i| idx.hostSlice(u32).?[i] = @intCast(i / (M / E));
        const params_t = try arena.allocTensor(&.{3}, .int32);
        params_t.hostSlice(i32).?[0] = @intCast(M);
        params_t.hostSlice(i32).?[1] = @intCast(E);
        params_t.hostSlice(i32).?[2] = @intCast(max_tiles);
        const t1 = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const c1 = try arena.allocTensor(&.{1}, .uint32);
        const t_shared = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const c_shared = try arena.allocTensor(&.{1}, .uint32);

        const ins = [_]qs.Tensor{ idx, params_t };
        const outs_p = [_]qs.Tensor{ t1, c1 };
        const outs_shared = [_]qs.Tensor{ t_shared, c_shared };
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "BM", .value = .{ .int = BM } },
            .{ .name = "MAXE", .value = .{ .int = 2048 } },
        };
        var v1 = try compileV1(allocator, &ctx, .{
            .name = "msv_gqmm_tile_scan_v1_bench",
            .input_names = &.{ "idx", "params" },
            .output_names = &.{ "tiles", "tile_count" },
            .source = v1_gqmm_scan_metal,
            .header = v1_nax_hdr,
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        }, &ins, &outs_p, &targs);
        defer v1.deinit(allocator);

        // Verify exact prefix of `tiles[0 .. n_tiles * 4]` + `tile_count` before timing
        // (unwritten suffix of `tiles` past `n_tiles * 4` is intentionally untouched by both arms).
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            try encodeV1(&ctx, &enc, &v1, &ins, &outs_p, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = t_shared, .tile_count = c_shared, .n_experts = E, .bm = BM });
            enc.end();
            _ = try cb.commitAndWait();
            const n_tiles = c1.hostSlice(u32).?[0];
            try std.testing.expectEqual(n_tiles, c_shared.hostSlice(u32).?[0]);
            try expectExactU32(t1.hostSlice(u32).?[0 .. n_tiles * 4], t_shared.hostSlice(u32).?[0 .. n_tiles * 4], "gate_tile_scan");
        }

        const Ctx = struct {
            qs_ctx: *qs.Context,
            v1: *const V1Compiled,
            ins: []const qs.Tensor,
            outs: []const qs.Tensor,
            idx: qs.Tensor,
            t: qs.Tensor,
            c: qs.Tensor,
        };
        var rc: Ctx = .{ .qs_ctx = &ctx, .v1 = &v1, .ins = &ins, .outs = &outs_shared, .idx = idx, .t = t_shared, .c = c_shared };
        const encOld = struct {
            fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ 1, 1, 1 }, .{ 1024, 1, 1 });
            }
        }.f;
        const encNew = struct {
            fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                _ = try gg.encodeTileScan(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{ .idx = s.idx, .tiles = s.t, .tile_count = s.c, .n_experts = E, .bm = BM });
            }
        }.f;
        const parity = [_]harness.ParityBuffer{harness.parityBuffer("tile_count", c_shared)};
        _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, "gather_qmm_tile_scan_M2048_E128_bm64", &rc, encOld, encNew, &parity, .{});
    }

    // Rows 9-11: GatherQmm SegDb (MXFP4 plain, NVFP4 paired routed) & Staged (NVFP4 w4x1 paired routed)
    {
        var arena = try ctx.createArena(128 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 16;
        const M: u32 = 1024;
        const N: u32 = 512;
        const K: u32 = 1024;
        const x = try arena.allocTensor(&.{ M, 1, K }, .bfloat16);
        const w_plain = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
        const w_fused = try arena.allocTensor(&.{ E, 2 * N, K / 8 }, .uint32);
        const sc_mx_plain = try arena.allocTensor(&.{ E, N, K / 32 }, .uint8);
        const sc_nv_fused = try arena.allocTensor(&.{ E, 2 * N, K / 16 }, .uint8);
        const idx = try arena.allocTensor(&.{M}, .uint32);
        const rmap = try arena.allocTensor(&.{M}, .uint32);
        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        const rw = try arena.allocTensor(&.{M}, .float32);
        const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
        const dummy_bf16 = try arena.allocTensor(&.{16}, .bfloat16);
        const y_shared = try arena.allocTensor(&.{ M, 1, N }, .bfloat16);

        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xE401, 0.25);
        fillPackedWeights(w_plain.hostSlice(u32).?, 0xE402);
        fillPackedWeights(w_fused.hostSlice(u32).?, 0xE407);
        fillFp4Scales(sc_mx_plain.hostSlice(u8).?, 0xE408, false, false);
        fillNvfp4FiniteScales(sc_nv_fused.hostSlice(u8).?, 0xE403);
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xE404, 0.9);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xE405, 0.9);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xE406, 0.5);
        @memset(dummy_f32.hostSlice(f32).?, 0.0);
        @memset(dummy_bf16.hostSlice(u16).?, 0);
        for (0..M) |i| {
            idx.hostSlice(u32).?[i] = @intCast(i / (M / E));
            rmap.hostSlice(u32).?[i] = @intCast(i);
        }

        const max_tiles = gg.gather_qmm.maxTilesFor(M, E, 64);
        const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const tile_count = try arena.allocTensor(&.{1}, .uint32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = 64 });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const db64_plan: gg.gather_qmm.Plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 };
        const parity = [_]harness.ParityBuffer{harness.parityBuffer("y", y_shared)};

        // Row 9: GatherQmm SegDb MXFP4 db64 plain (E=16, M=1024, N=512, K=1024)
        {
            const v1_params = try arena.allocTensor(&.{4}, .int32);
            v1_params.hostSlice(i32).?[0] = N;
            v1_params.hostSlice(i32).?[1] = K;
            v1_params.hostSlice(i32).?[2] = 0;
            v1_params.hostSlice(i32).?[3] = 0;
            const ins = [_]qs.Tensor{ x, w_plain, sc_mx_plain, dummy_bf16, tiles, tile_count, v1_params };
            const outs = [_]qs.Tensor{y_shared};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "GS", .value = .{ .int = 32 } },
                .{ .name = "BITS", .value = .{ .int = 4 } },
                .{ .name = "MX", .value = .{ .int = 1 } },
                .{ .name = "SCHED", .value = .{ .int = 1 } },
                .{ .name = "ALIGN_N", .value = .{ .bool_ = true } },
                .{ .name = "ALIGN_K", .value = .{ .bool_ = true } },
                .{ .name = "BM", .value = .{ .int = 64 } },
                .{ .name = "BK", .value = .{ .int = 64 } },
                .{ .name = "GX", .value = .{ .int = 32 } },
                .{ .name = "PAD", .value = .{ .int = 0 } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "msv_gqmm_segdb_plain_v1_bench",
                .input_names = &.{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" },
                .output_names = &.{"y"},
                .source = v1_gqmm_plain_metal,
                .header = v1_nax_hdr,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const cols = N / 64;
            const grid_y = ((max_tiles + 31) / 32) * cols;
            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                gy: u32,
                x: qs.Tensor,
                w: qs.Tensor,
                sc: qs.Tensor,
                tiles: qs.Tensor,
                tile_count: qs.Tensor,
                y: qs.Tensor,
                p: gg.gather_qmm.Plan,
            };
            var rc: Ctx = .{
                .qs_ctx = &ctx,
                .v1 = &v1,
                .ins = &ins,
                .outs = &outs,
                .gy = grid_y,
                .x = x,
                .w = w_plain,
                .sc = sc_mx_plain,
                .tiles = tiles,
                .tile_count = tile_count,
                .y = y_shared,
                .p = db64_plan,
            };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ 32, s.gy, 1 }, .{ 32, 2, 2 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeGatherQmm(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{
                        .format = .{ .bits = 4, .group = 32, .mx = true },
                        .x = s.x,
                        .w = s.w,
                        .scales = s.sc,
                        .tiles = s.tiles,
                        .tile_count = s.tile_count,
                        .y = s.y,
                        .override_plan = s.p,
                    });
                }
            }.f;
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, "gather_qmm_segdb_mxfp4_db64_plain_E16_M1024", &rc, encOld, encNew, &parity, .{});
        }

        // Row 10: GatherQmm SegDb NVFP4 db64 paired routed (E=16, M=1024, N=512, K=1024)
        {
            const v1_params = try arena.allocTensor(&.{4}, .int32);
            v1_params.hostSlice(i32).?[0] = 2 * N;
            v1_params.hostSlice(i32).?[1] = K;
            v1_params.hostSlice(i32).?[2] = N;
            v1_params.hostSlice(i32).?[3] = @bitCast(@as(f32, 7.0));
            const ins = [_]qs.Tensor{ x, w_fused, sc_nv_fused, dummy_bf16, w_fused, sc_nv_fused, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, gsc, usc, rw, dummy_f32 };
            const outs = [_]qs.Tensor{y_shared};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "GS", .value = .{ .int = 16 } },
                .{ .name = "BITS", .value = .{ .int = 4 } },
                .{ .name = "MX", .value = .{ .int = 1 } },
                .{ .name = "SCHED", .value = .{ .int = 1 } },
                .{ .name = "ALIGN_N", .value = .{ .bool_ = true } },
                .{ .name = "ALIGN_K", .value = .{ .bool_ = true } },
                .{ .name = "BM", .value = .{ .int = 64 } },
                .{ .name = "BK", .value = .{ .int = 64 } },
                .{ .name = "GX", .value = .{ .int = 32 } },
                .{ .name = "PAD", .value = .{ .int = 0 } },
                .{ .name = "EPI", .value = .{ .int = -1 } },
                .{ .name = "ESC", .value = .{ .int = 3 } },
                .{ .name = "WEIGHTED", .value = .{ .bool_ = false } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "msv_gqmm_segdb_pair_v1_bench",
                .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw", "row_wt" },
                .output_names = &.{"y"},
                .source = v1_gqmm_mapped_metal,
                .header = v1_mapped_hdr,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const cols = (2 * N) / 64;
            const grid_y = ((max_tiles + 31) / 32) * cols;
            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                gy: u32,
                x: qs.Tensor,
                w: qs.Tensor,
                sc: qs.Tensor,
                tiles: qs.Tensor,
                tile_count: qs.Tensor,
                rmap: qs.Tensor,
                gsc: qs.Tensor,
                usc: qs.Tensor,
                rw: qs.Tensor,
                dummy_f32: qs.Tensor,
                y: qs.Tensor,
                p: gg.gather_qmm.Plan,
            };
            var rc: Ctx = .{
                .qs_ctx = &ctx,
                .v1 = &v1,
                .ins = &ins,
                .outs = &outs,
                .gy = grid_y,
                .x = x,
                .w = w_fused,
                .sc = sc_nv_fused,
                .tiles = tiles,
                .tile_count = tile_count,
                .rmap = rmap,
                .gsc = gsc,
                .usc = usc,
                .rw = rw,
                .dummy_f32 = dummy_f32,
                .y = y_shared,
                .p = db64_plan,
            };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ 32, s.gy, 1 }, .{ 32, 2, 2 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeGatherQmmPaired(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{
                        .format = .{ .bits = 4, .group = 16, .mx = true },
                        .x = s.x,
                        .w = s.w,
                        .scales = s.sc,
                        .up_w = s.w,
                        .up_scales = s.sc,
                        .fused_bank = true,
                        .tiles = s.tiles,
                        .tile_count = s.tile_count,
                        .rmap = s.rmap,
                        .epilogue = .{ .routed = .{ .rw = s.rw, .limit = 7.0 } },
                        .expert_scales = .{ .gate = s.gsc, .up = s.usc },
                        .y = s.y,
                        .dummy_f32 = s.dummy_f32,
                        .override_plan = s.p,
                    });
                }
            }.f;
            _ = try harness.runStandardSpeedRow(
                allocator,
                &gate,
                &ctx,
                "gather_qmm_segdb_nvfp4_db64_paired_E16_M1024",
                &rc,
                encOld,
                encNew,
                &parity,
                .{ .rounds = 25, .min_cb_ns = 4_000_000.0 },
            );
        }

        // Row 11: GatherQmmStaged NVFP4 paired routed (E=16, M=1024, N=512, K=1024, bm=64 wm=4 wn=1)
        {
            const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .bn = 64, .bk = 64 };
            const v1_params = try arena.allocTensor(&.{4}, .int32);
            v1_params.hostSlice(i32).?[0] = 2 * N;
            v1_params.hostSlice(i32).?[1] = K;
            v1_params.hostSlice(i32).?[2] = N;
            v1_params.hostSlice(i32).?[3] = @bitCast(@as(f32, 7.0));
            const ins = [_]qs.Tensor{ x, w_fused, sc_nv_fused, dummy_bf16, w_fused, sc_nv_fused, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, gsc, usc, rw };
            const outs = [_]qs.Tensor{y_shared};
            const targs = [_]qmlx.custom_kernel.TemplateBinding{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "GS", .value = .{ .int = 16 } },
                .{ .name = "BITS", .value = .{ .int = 4 } },
                .{ .name = "MX", .value = .{ .int = 1 } },
                .{ .name = "BM", .value = .{ .int = 64 } },
                .{ .name = "WM", .value = .{ .int = 4 } },
                .{ .name = "WN", .value = .{ .int = 1 } },
                .{ .name = "BN", .value = .{ .int = 64 } },
                .{ .name = "BK", .value = .{ .int = 64 } },
                .{ .name = "GX", .value = .{ .int = 32 } },
                .{ .name = "AS", .value = .{ .int = 0 } },
                .{ .name = "NW", .value = .{ .int = 2 * N } },
                .{ .name = "KD", .value = .{ .int = K } },
                .{ .name = "EPI", .value = .{ .int = -1 } },
                .{ .name = "MAP", .value = .{ .bool_ = false } },
                .{ .name = "ESC", .value = .{ .int = 3 } },
            };
            var v1 = try compileV1(allocator, &ctx, .{
                .name = "msv_gqmm_staged_pair_v1_bench",
                .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
                .output_names = &.{"y"},
                .source = v1_gqmm_staged_metal,
                .header = v1_staged_hdr,
                .atomic_outputs = false,
                .math_mode = .mlx_safe,
            }, &ins, &outs, &targs);
            defer v1.deinit(allocator);

            const cols = (2 * N) / tile.bn;
            const grid_x = tile.gx;
            const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;

            const Ctx = struct {
                qs_ctx: *qs.Context,
                v1: *const V1Compiled,
                ins: []const qs.Tensor,
                outs: []const qs.Tensor,
                gx: u32,
                gy: u32,
                x: qs.Tensor,
                w: qs.Tensor,
                sc: qs.Tensor,
                tiles: qs.Tensor,
                tile_count: qs.Tensor,
                gsc: qs.Tensor,
                usc: qs.Tensor,
                rw: qs.Tensor,
                dummy_f32: qs.Tensor,
                y: qs.Tensor,
                tile: gg.gather_qmm.StagedTile,
            };
            var rc: Ctx = .{
                .qs_ctx = &ctx,
                .v1 = &v1,
                .ins = &ins,
                .outs = &outs,
                .gx = grid_x,
                .gy = grid_y,
                .x = x,
                .w = w_fused,
                .sc = sc_nv_fused,
                .tiles = tiles,
                .tile_count = tile_count,
                .gsc = gsc,
                .usc = usc,
                .rw = rw,
                .dummy_f32 = dummy_f32,
                .y = y_shared,
                .tile = tile,
            };
            const encOld = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ s.gx, s.gy, 1 }, .{ 32, 1, 4 });
                }
            }.f;
            const encNew = struct {
                fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                    _ = try gg.encodeGatherQmmStagedPaired(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{
                        .format = .{ .bits = 4, .group = 16, .mx = true },
                        .x = s.x,
                        .w = s.w,
                        .scales = s.sc,
                        .up_w = s.w,
                        .up_scales = s.sc,
                        .fused_bank = true,
                        .tiles = s.tiles,
                        .tile_count = s.tile_count,
                        .epilogue = .{ .routed = .{ .rw = s.rw, .limit = 7.0 } },
                        .expert_scales = .{ .gate = s.gsc, .up = s.usc },
                        .y = s.y,
                        .dummy_f32 = s.dummy_f32,
                        .override_tile = s.tile,
                    });
                }
            }.f;
            _ = try harness.runStandardSpeedRow(allocator, &gate, &ctx, "gather_qmm_staged_nvfp4_E16_M1024", &rc, encOld, encNew, &parity, .{});
        }
    }

    // Rows 12-13: DeepSeek served MXFP4 stagedPlan (b64_w4x1_n64_k64) and wide_down (b64_w4x1_n64_k32)
    try runStagedMxfp4SpeedRows(allocator, &ctx, &gate);

    try gate.finish(13, "pkg_c_gemm_gather");
    try harness.doneSpeedGate();
    speed_done = true;
}

/// Shared runner for the two served DeepSeek MXFP4 staged down-projection tiles:
///   - `stagedPlan`: `bm=64, wm=4, wn=1, gx=32, bn=64, bk=64` (E=16, M=1024, N=512, K=1024)
///   - `wide_down`:  `bm=64, wm=4, wn=1, gx=32, bn=64, bk=32` (E=16, M=1536, N=512, K=1024; M/E = 96 >= 96)
fn runStagedMxfp4SpeedRows(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    gate: *harness.SpeedGate,
) !void {
    const v1_nax_hdr = try buildV1Fp4Header(allocator);
    defer allocator.free(v1_nax_hdr);
    const v1_mapped_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ v1_nax_hdr, v1_gqmm_mapped_hdr_metal });
    defer allocator.free(v1_mapped_hdr);
    const v1_staged_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 0\n{s}\n", .{ v1_mapped_hdr, v1_gqmm_staged_hdr_metal });
    defer allocator.free(v1_staged_hdr);

    const RowSpec = struct {
        label: []const u8,
        v1_name: [:0]const u8,
        m_rows: u32,
        use_wide_down: bool,
    };
    const specs = [_]RowSpec{
        .{
            .label = "gather_qmm_staged_mxfp4_w4x1_k64_E16_M1024",
            .v1_name = "msv_gqmm_staged_mxfp4_k64_v1_bench",
            .m_rows = 1024,
            .use_wide_down = false,
        },
        .{
            .label = "gather_qmm_staged_mxfp4_wide_down_k32_E16_M1536",
            .v1_name = "msv_gqmm_staged_mxfp4_k32_v1_bench",
            .m_rows = 1536,
            .use_wide_down = true,
        },
    };

    for (specs) |sp| {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 16;
        const M: u32 = sp.m_rows;
        const N: u32 = 512;
        const K: u32 = 1024;
        const tile: gg.gather_qmm.StagedTile = if (sp.use_wide_down)
            gg.gather_qmm.stagedDownWide(M, E).?
        else
            gg.gather_qmm.stagedPlan(M, E);

        const x = try arena.allocTensor(&.{ @intCast(M), 1, K }, .bfloat16);
        const w_plain = try arena.allocTensor(&.{ E, N, K / 8 }, .uint32);
        const sc_mx_plain = try arena.allocTensor(&.{ E, N, K / 32 }, .uint8);
        const idx = try arena.allocTensor(&.{@intCast(M)}, .uint32);
        const rmap = try arena.allocTensor(&.{@intCast(M)}, .uint32);
        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        const rw = try arena.allocTensor(&.{@intCast(M)}, .float32);
        const dummy_bf16 = try arena.allocTensor(&.{16}, .bfloat16);
        const y_shared = try arena.allocTensor(&.{ @intCast(M), 1, N }, .bfloat16);

        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xE401, 0.25);
        fillPackedWeights(w_plain.hostSlice(u32).?, 0xE402);
        fillFp4Scales(sc_mx_plain.hostSlice(u8).?, 0xE408, false, false);
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xE404, 0.9);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xE405, 0.9);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xE406, 0.5);
        @memset(dummy_bf16.hostSlice(u16).?, 0);
        const per_e = M / E;
        const idx_h = idx.hostSlice(u32).?;
        const rmap_h = rmap.hostSlice(u32).?;
        for (0..M) |r| {
            idx_h[r] = @intCast(r / per_e);
            rmap_h[r] = @intCast(r);
        }

        const max_tiles = gg.gather_qmm.maxTilesFor(M, E, tile.bm);
        const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const tile_count = try arena.allocTensor(&.{1}, .uint32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{
                .idx = idx,
                .tiles = tiles,
                .tile_count = tile_count,
                .n_experts = E,
                .bm = tile.bm,
            });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const v1_params = try arena.allocTensor(&.{4}, .int32);
        v1_params.hostSlice(i32).?[0] = N;
        v1_params.hostSlice(i32).?[1] = K;
        v1_params.hostSlice(i32).?[2] = 0;
        v1_params.hostSlice(i32).?[3] = 0;
        const ins = [_]qs.Tensor{ x, w_plain, sc_mx_plain, dummy_bf16, w_plain, sc_mx_plain, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, gsc, usc, rw };
        const outs = [_]qs.Tensor{y_shared};
        const targs = [_]qmlx.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "GS", .value = .{ .int = 32 } },
            .{ .name = "BITS", .value = .{ .int = 4 } },
            .{ .name = "MX", .value = .{ .int = 1 } },
            .{ .name = "BM", .value = .{ .int = @intCast(tile.bm) } },
            .{ .name = "WM", .value = .{ .int = @intCast(tile.wm) } },
            .{ .name = "WN", .value = .{ .int = @intCast(tile.wn) } },
            .{ .name = "BN", .value = .{ .int = @intCast(tile.bn) } },
            .{ .name = "BK", .value = .{ .int = @intCast(tile.bk) } },
            .{ .name = "GX", .value = .{ .int = @intCast(tile.gx) } },
            .{ .name = "AS", .value = .{ .int = 0 } },
            .{ .name = "NW", .value = .{ .int = N } },
            .{ .name = "KD", .value = .{ .int = K } },
            .{ .name = "EPI", .value = .{ .int = 0 } },
            .{ .name = "MAP", .value = .{ .bool_ = false } },
            .{ .name = "ESC", .value = .{ .int = 0 } },
        };
        var v1 = try compileV1(allocator, ctx, .{
            .name = sp.v1_name,
            .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw" },
            .output_names = &.{"y"},
            .source = v1_gqmm_staged_metal,
            .header = v1_staged_hdr,
            .atomic_outputs = false,
            .math_mode = .mlx_safe,
        }, &ins, &outs, &targs);
        defer v1.deinit(allocator);

        const cols = N / tile.bn;
        const grid_x = tile.gx;
        const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
        const Ctx = struct {
            qs_ctx: *qs.Context,
            v1: *const V1Compiled,
            ins: []const qs.Tensor,
            outs: []const qs.Tensor,
            gx: u32,
            gy: u32,
            x: qs.Tensor,
            w: qs.Tensor,
            sc: qs.Tensor,
            tiles: qs.Tensor,
            tile_count: qs.Tensor,
            y: qs.Tensor,
            override_tile: ?gg.gather_qmm.StagedTile,
        };
        var rc: Ctx = .{
            .qs_ctx = ctx,
            .v1 = &v1,
            .ins = &ins,
            .outs = &outs,
            .gx = grid_x,
            .gy = grid_y,
            .x = x,
            .w = w_plain,
            .sc = sc_mx_plain,
            .tiles = tiles,
            .tile_count = tile_count,
            .y = y_shared,
            .override_tile = if (sp.use_wide_down) tile else null,
        };
        const encOld = struct {
            fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                try encodeV1(s.qs_ctx, enc, s.v1, s.ins, s.outs, .{ s.gx, s.gy, 1 }, .{ 32, 1, 4 });
            }
        }.f;
        const encNew = struct {
            fn f(s: *Ctx, enc: *qs.Encoder) anyerror!void {
                _ = try gg.encodeGatherQmmStaged(s.qs_ctx.dev, &s.qs_ctx.pipelines, enc, .{
                    .format = .{ .bits = 4, .group = 32, .mx = true },
                    .x = s.x,
                    .w = s.w,
                    .scales = s.sc,
                    .tiles = s.tiles,
                    .tile_count = s.tile_count,
                    .y = s.y,
                    .override_tile = s.override_tile,
                });
            }
        }.f;
        const parity = [_]harness.ParityBuffer{harness.parityBuffer("y", y_shared)};
        _ = try harness.runStandardSpeedRow(allocator, gate, ctx, sp.label, &rc, encOld, encNew, &parity, .{});
    }
}

test "gpu-pkg-c-staged-mxfp4-gate: DeepSeek served MXFP4 stagedPlan (k64) and wide_down (k32) vs verbatim v1" {
    const allocator = std.testing.allocator;
    try harness.initSpeedGate();
    var speed_done = false;
    errdefer if (!speed_done) harness.unwindSpeedGate();

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var gate: harness.SpeedGate = .{};
    try runStagedMxfp4SpeedRows(allocator, &ctx, &gate);
    try gate.finish(2, "pkg_c_staged_mxfp4");
    try harness.doneSpeedGate();
    speed_done = true;
}
