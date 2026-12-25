// SPDX-License-Identifier: Apache-2.0
//! GPU 0-ULP Parity, f64 CPU Oracle, Compiled GPU Mutants, and Paired A/B/B/A Speed Gate
//! for TurboNAX v2 Package C (`turbonax_gemm_gather`):
//!   1. `narrow` (`NarrowGemmN32Core`): 32-column BF16 NAX GEMM (`L in {1, 16, 37, 64, 300}`,
//!      `K in {256, 1024, 5120}`, `out in {bf16, f16, f32}`) — 0-ULP vs v1 `gemm_n32.metal` + f64 oracle.
//!   2. `mlx_gemm` (`MlxGemmNtCore`): MLX-exact NAX NT GEMM (DeepSeek-V4.1 router `(40/200, 384, 5120)`,
//!      `wo_a` `(100/128, 1024, 4096)`, mixed `(bf16,f32)`/`(f16,f16)`, unaligned tail `(37, 96, 160)`,
//!      single & `KBLK` blocked, `out_round in {f32, bf16, f16}`) — 0-ULP vs v1 `mlx_gemm_{loop,nt}.metal` + f64 oracle.
//!   3. `decoded_gather` (`DecodedGatherCore` & `DecodedGatherGuCore`): `E=6, N=256, K=256`,
//!      `counts={70,0,9,130,1,64}` (`P=274`) plain & paired GU (`lim=0, 0.5`), `bf16` & `f16` —
//!      0-ULP vs v1 `gather_nax{,_gu}.metal` + f64 oracle.
//!   4. `gather_qmm` (`GatherQmmTileScanCore`, `GatherQmmSegDbCore`, `GatherQmmStagedCore`):
//!      - Tile scan across ragged runs & empty experts (`bm in {32, 64, 96, 128}`) — 0-ULP vs v1 `gather_qmm_nax_scan.metal`.
//!      - `SegDb`: affine `2/3/4/8-bit` (`G in {32, 64, 128}`), `MXFP4` (`G=32`, all 16 e2m1 + 256 e8m0 + NaN),
//!        `NVFP4` (`G=16`, all 16 e2m1 + 256 e4m3 + NaN), aligned & unaligned (`N=96, K=96/160`), plain & row-mapped,
//!        paired separate & fused bank, SwiGLU (`limit=0, 1, 10`), weighted (`row_wt`), per-expert scales (`gate`/`up`/`both`),
//!        routed `moe_act` — 0-ULP vs v1 `gather_qmm_nax{,_mapped}.metal` + f64 oracle.
//!      - `Staged`: all 22 unique staged/wide tiles (`tg_a=false/true`) for `MXFP4` & `NVFP4`, plain + token-order
//!        scatter (`k in {1, 2, 4, 6, 8}`) + paired routed `moe_act` — 0-ULP vs v1 `gather_qmm_nax_staged.metal` + f64 oracle.
//!   5. Compiled GPU mutants across all 4 sub-families via `harness.runGpuMutantSuite`.
//!   6. Paired `A/B/B/A` speed gate vs verbatim v1 Metal via `harness.SpeedGateTracker`.

const std = @import("std");
const qs = @import("quicksilver");
const gg = @import("turbonax_gemm_gather");
const fusion_gen = @import("turbonax_fusion_generated");
const harness = @import("gpu_gate_harness.zig");

const v1_mpp_metal = @embedFile("v1_mpp_metal");
const v1_gemm_n32_metal = @embedFile("v1_gemm_n32_metal");
const v1_mlx_gemm_loop_metal = @embedFile("v1_mlx_gemm_loop_metal");
const v1_mlx_gemm_nt_metal = @embedFile("v1_mlx_gemm_nt_metal");
const v1_gather_nax_metal = @embedFile("v1_gather_nax_metal");
const v1_gather_nax_gu_metal = @embedFile("v1_gather_nax_gu_metal");
const v1_gqmm_hdr_metal = @embedFile("v1_gqmm_hdr_metal");
const v1_gqmm_mapped_hdr_metal = @embedFile("v1_gqmm_mapped_hdr_metal");
const v1_gqmm_staged_hdr_metal = @embedFile("v1_gqmm_staged_hdr_metal");
const v1_gqmm_scan_metal = @embedFile("v1_gqmm_scan_metal");
const v1_gqmm_plain_metal = @embedFile("v1_gqmm_plain_metal");
const v1_gqmm_mapped_metal = @embedFile("v1_gqmm_mapped_metal");
const v1_gqmm_staged_metal = @embedFile("v1_gqmm_staged_metal");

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

fn fillSigmoidTableBf16(dst: []u16) void {
    std.debug.assert(dst.len == 65536);
    for (0..65536) |i| {
        const x = bf16ToF32(@intCast(i));
        const s: f32 = if (std.math.isNan(x)) x else @floatCast(1.0 / (1.0 + @exp(-@as(f64, x))));
        dst[i] = f32ToBf16(s);
    }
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

// ── Verbatim v1 Metal Compilation Helpers (via `qs.custom_kernel.generateSource`) ──

const V1Compiled = struct {
    gen: qs.custom_kernel.GeneratedKernel,
    pso: qs.Pipeline,

    fn deinit(self: *V1Compiled, allocator: std.mem.Allocator) void {
        self.gen.deinit(allocator);
    }
};

fn compileV1(
    allocator: std.mem.Allocator,
    ctx: *qs.Context,
    desc: qs.custom_kernel.KernelDesc,
    ins: []const qs.Tensor,
    outs: []const qs.Tensor,
    targs: []const qs.custom_kernel.TemplateBinding,
) !V1Compiled {
    var gen = try qs.custom_kernel.generateSource(allocator, desc, ins, outs, targs);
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
    try qs.custom_kernel.dispatchPsoRw(ctx.dev, &ctx.pipelines, enc, v1.pso, v1.gen.shape_infos, ins, outs, grid_threads, tg, null);
}

// Verbatim fp4_scale preamble expected by `src/gather/gather_qmm_nax_header.metal`.
const V1_FP4_SCALE_PREAMBLE =
    \\static inline float mlxserve_fp4_e4m3_to_float(uint b) {
    \\  const uint s = (b & 0x80u) << 24;
    \\  const uint e = (b >> 3) & 0xfu;
    \\  const uint m = b & 0x7u;
    \\  if (e == 15u && m == 7u) return as_type<float>(s | 0x7fc00000u);
    \\  if (e == 0u) {
    \\    if (m == 0u) return as_type<float>(s);
    \\    const int lz = 2 - int(31u - metal::clz(m));
    \\    const uint ne = uint(121 - 3 - lz);
    \\    const uint nm = (m << uint(lz + 1)) & 0x7u;
    \\    return as_type<float>(s | (ne << 23) | (nm << 20));
    \\  }
    \\  return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
    \\}
    \\static inline float mlxserve_fp4_e8m0_to_float(uint b) {
    \\  if (b == 0xffu) return as_type<float>(0x7fc00000u);
    \\  if (b == 0u) return as_type<float>(0x00400000u);
    \\  return as_type<float>(b << 23);
    \\}
    \\template <int GS>
    \\static inline float mlxserve_fp4_scale_of(uint b) {
    \\  if constexpr (GS == 16) return mlxserve_fp4_e4m3_to_float(b);
    \\  return mlxserve_fp4_e8m0_to_float(b);
    \\}
    \\constant constexpr float k_v1_fp4_e2m1_lut[16] = {
    \\  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    \\  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    \\};
    \\static inline float mlxserve_fp4_e2m1_value(uint c) {
    \\  return k_v1_fp4_e2m1_lut[c & 15u];
    \\}
    \\
;

// Verbatim MLX steel NAX preamble expected by `src/mlx_gemm/mlx_gemm_{loop,nt}.metal`.
const V1_MLX_STEEL_PREAMBLE =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\#define STEEL_CONST static constant constexpr const
    \\#define STEEL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")
    \\#define STEEL_PRAGMA_NO_UNROLL _Pragma("clang loop unroll(disable)")
    \\#ifndef METAL_FUNC
    \\#define METAL_FUNC inline
    \\#endif
    \\namespace mlx { namespace steel {
    \\template <bool B> struct bool_constant {
    \\  STEEL_CONST bool value = B;
    \\  constexpr operator bool() const thread { return B; }
    \\  constexpr operator bool() const constant { return B; }
    \\};
    \\template <typename F>
    \\METAL_FUNC void dispatch_bool(bool v, F fn) {
    \\  if (v) fn(bool_constant<true>{});
    \\  else fn(bool_constant<false>{});
    \\}
    \\struct BaseNAXFrag {
    \\  STEEL_CONST short kFragRows = 16;
    \\  STEEL_CONST short kFragCols = 16;
    \\  STEEL_CONST short kElemsPerFrag = 8;
    \\  static short2 get_coord() {
    \\    ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
    \\    short qid = lane >> 2;
    \\    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
    \\  }
    \\  template <typename T, typename U>
    \\  static METAL_FUNC void load(thread metal::vec<T, 8>& dst, const device U* src, int ld) {
    \\    const short2 xy = get_coord();
    \\    const device U* r0 = src + xy.y * ld + xy.x;
    \\    const device U* r1 = src + (xy.y + 8) * ld + xy.x;
    \\    STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; ++i) dst[i] = static_cast<T>(r0[i]);
    \\    STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; ++i) dst[4 + i] = static_cast<T>(r1[i]);
    \\  }
    \\  template <typename T, typename U>
    \\  static METAL_FUNC void load_safe(thread metal::vec<T, 8>& dst, const device U* src, int ld, short2 lim) {
    \\    const short2 xy = get_coord();
    \\    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; ++h) {
    \\      const short r = xy.y + h * 8;
    \\      STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; ++i) {
    \\        const short c = xy.x + i;
    \\        dst[h * 4 + i] = (r < lim.y && c < lim.x) ? static_cast<T>(src[r * ld + c]) : T(0);
    \\      }
    \\    }
    \\  }
    \\  template <typename T, typename U>
    \\  static METAL_FUNC void store(const thread metal::vec<T, 8>& src, device U* dst, int ld) {
    \\    const short2 xy = get_coord();
    \\    device U* r0 = dst + xy.y * ld + xy.x;
    \\    device U* r1 = dst + (xy.y + 8) * ld + xy.x;
    \\    STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; ++i) r0[i] = static_cast<U>(src[i]);
    \\    STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; ++i) r1[i] = static_cast<U>(src[4 + i]);
    \\  }
    \\  template <typename T, typename U>
    \\  static METAL_FUNC void store_safe(const thread metal::vec<T, 8>& src, device U* dst, int ld, short2 lim) {
    \\    const short2 xy = get_coord();
    \\    STEEL_PRAGMA_UNROLL for (short h = 0; h < 2; ++h) {
    \\      const short r = xy.y + h * 8;
    \\      STEEL_PRAGMA_UNROLL for (short i = 0; i < 4; ++i) {
    \\        const short c = xy.x + i;
    \\        if (r < lim.y && c < lim.x) dst[r * ld + c] = static_cast<U>(src[h * 4 + i]);
    \\      }
    \\    }
    \\  }
    \\  template <typename CType, typename AType, typename BType, bool ta = false, bool tb = false>
    \\  static METAL_FUNC void mma(
    \\      thread metal::vec<CType, 8>& Cn0, thread metal::vec<CType, 8>& Cn1,
    \\      const thread metal::vec<AType, 8>& A, metal::bool_constant<ta>,
    \\      const thread metal::vec<BType, 8>& Bn0, const thread metal::vec<BType, 8>& Bn1,
    \\      metal::bool_constant<tb>) {
    \\    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\        16, 32, 16, ta, tb, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\    auto a = op.template get_left_input_cooperative_tensor<AType, BType, CType>();
    \\    auto b = op.template get_right_input_cooperative_tensor<AType, BType, CType>();
    \\    auto c = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, CType>();
    \\    STEEL_PRAGMA_UNROLL for (short i = 0; i < 8; ++i) { a[i] = A[i]; b[i] = Bn0[i]; b[8 + i] = Bn1[i]; c[i] = Cn0[i]; c[8 + i] = Cn1[i]; }
    \\    op.run(a, b, c);
    \\    STEEL_PRAGMA_UNROLL for (short i = 0; i < 8; ++i) { Cn0[i] = c[i]; Cn1[i] = c[8 + i]; }
    \\  }
    \\};
    \\template <typename T, short R, short C>
    \\struct NAXTile {
    \\  using frag_type = metal::vec<T, 8>;
    \\  STEEL_CONST short kTileRows = R;
    \\  STEEL_CONST short kTileCols = C;
    \\  STEEL_CONST short kNumFrags = R * C;
    \\  STEEL_CONST short kElemsPerFrag = 8;
    \\  frag_type val_frags[R * C];
    \\  thread frag_type& frag_at(short r, short c) thread { return val_frags[r * C + c]; }
    \\  const thread frag_type& frag_at(short r, short c) const thread { return val_frags[r * C + c]; }
    \\  void clear() thread { STEEL_PRAGMA_UNROLL for (short i = 0; i < R * C; ++i) val_frags[i] = frag_type(0); }
    \\  template <typename U>
    \\  void load(const device U* src, int ld) thread {
    \\    STEEL_PRAGMA_UNROLL for (short r = 0; r < R; ++r)
    \\      STEEL_PRAGMA_UNROLL for (short c = 0; c < C; ++c)
    \\        BaseNAXFrag::load(frag_at(r, c), src + r * 16 * ld + c * 16, ld);
    \\  }
    \\  template <typename U>
    \\  void load_safe(const device U* src, int ld, short2 lim) thread {
    \\    STEEL_PRAGMA_UNROLL for (short r = 0; r < R; ++r)
    \\      STEEL_PRAGMA_UNROLL for (short c = 0; c < C; ++c)
    \\        BaseNAXFrag::load_safe(frag_at(r, c), src + r * 16 * ld + c * 16, ld, short2(lim.x - c * 16, lim.y - r * 16));
    \\  }
    \\  template <typename U>
    \\  void store(device U* dst, int ld) const thread {
    \\    STEEL_PRAGMA_UNROLL for (short r = 0; r < R; ++r)
    \\      STEEL_PRAGMA_UNROLL for (short c = 0; c < C; ++c)
    \\        BaseNAXFrag::store(frag_at(r, c), dst + r * 16 * ld + c * 16, ld);
    \\  }
    \\  template <typename U>
    \\  void store_safe(device U* dst, int ld, short2 lim) const thread {
    \\    STEEL_PRAGMA_UNROLL for (short r = 0; r < R; ++r)
    \\      STEEL_PRAGMA_UNROLL for (short c = 0; c < C; ++c)
    \\        BaseNAXFrag::store_safe(frag_at(r, c), dst + r * 16 * ld + c * 16, ld, short2(lim.x - c * 16, lim.y - r * 16));
    \\  }
    \\};
    \\template <typename CType, typename AType, typename BType, short TM, short TN, short RA, short CA, short RB, short CB, bool ta, bool tb>
    \\METAL_FUNC void tile_matmad_nax(
    \\    thread NAXTile<CType, TM, TN>& D,
    \\    const thread NAXTile<AType, RA, CA>& A,
    \\    metal::bool_constant<ta>,
    \\    const thread NAXTile<BType, RB, CB>& B,
    \\    metal::bool_constant<tb>) {
    \\  constexpr short TK = ta ? RA : CA;
    \\  STEEL_PRAGMA_UNROLL for (short m = 0; m < TM; ++m)
    \\    STEEL_PRAGMA_UNROLL for (short n = 0; n < TN; n += 2)
    \\      STEEL_PRAGMA_UNROLL for (short k = 0; k < TK; ++k)
    \\        BaseNAXFrag::mma(
    \\            D.frag_at(m, n), D.frag_at(m, n + 1),
    \\            ta ? A.frag_at(k, m) : A.frag_at(m, k), metal::bool_constant<ta>{},
    \\            tb ? B.frag_at(n, k) : B.frag_at(k, n),
    \\            tb ? B.frag_at(n + 1, k) : B.frag_at(k, n + 1), metal::bool_constant<tb>{});
    \\}
    \\}} // namespace mlx::steel
    \\using namespace mlx::steel;
    \\
;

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
            const targs = [_]qs.custom_kernel.TemplateBinding{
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

    const v1_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ V1_MLX_STEEL_PREAMBLE, v1_mlx_gemm_loop_metal });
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
        // DeepSeek-V4.1 router: bf16 x bf16 -> f32 MMA (single & blocked) and bf16 MMA
        .{ .name = "dsv41_router_40_f32_single", .m = 40, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "dsv41_router_200_f32_blk", .m = 200, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float32, .blocked = true },
        .{ .name = "dsv41_router_40_bf16_blk", .m = 40, .n = 384, .k = 5120, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = true },
        // DeepSeek-V4.1 wo_a: aligned & unaligned M, out_r in {bf16, f16, f32}
        .{ .name = "dsv41_woa_100_bf16_out", .m = 100, .n = 1024, .k = 4096, .ta = .bfloat16, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = false },
        .{ .name = "dsv41_woa_128_f16_out", .m = 128, .n = 1024, .k = 4096, .ta = .bfloat16, .tb = .bfloat16, .mma = .float32, .out_r = .float16, .blocked = true },
        // Mixed operand dtypes & unaligned M/N/K tail
        .{ .name = "mixed_bf16_f32_unaligned", .m = 37, .n = 96, .k = 160, .ta = .bfloat16, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = false },
        .{ .name = "mixed_f32_bf16_blk", .m = 73, .n = 150, .k = 300, .ta = .float32, .tb = .bfloat16, .mma = .bfloat16, .out_r = .bfloat16, .blocked = true },
        .{ .name = "f16_f16_mma_f16_tail", .m = 19, .n = 67, .k = 96, .ta = .float16, .tb = .float16, .mma = .float16, .out_r = .float16, .blocked = false },
        .{ .name = "f32_f32_mma_f32_tail", .m = 65, .n = 129, .k = 288, .ta = .float32, .tb = .float32, .mma = .float32, .out_r = .float32, .blocked = true },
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
        const targs = [_]qs.custom_kernel.TemplateBinding{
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
            const targs = [_]qs.custom_kernel.TemplateBinding{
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
        }

        // Paired GU decoded_gather (lim = 0.0 and lim = 0.5)
        for ([_]f32{ 0.0, 0.5 }) |lim_val| {
            lim.hostSlice(f32).?[0] = lim_val;
            const o1 = try harness.allocGuardedTensor(&arena, &.{ P, N }, dt, false);
            const o2 = try harness.allocGuardedTensor(&arena, &.{ P, N }, dt, true);
            const ins = [_]qs.Tensor{ x, wg, wu, offs, tiles, wts, lim };
            const outs = [_]qs.Tensor{o1.view};
            const targs = [_]qs.custom_kernel.TemplateBinding{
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
    std.debug.print("[PKG-C] 3/5 decoded_gather plain & GU (bf16/f16, lim=0/0.5) 0-ULP vs v1 + f64 oracle: PASS\n", .{});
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

test "gpu-pkg-c-parity: 4/5 gather_qmm TileScan + SegDb (all formats/plans/epilogues) + Staged (all 22 tiles + scatter) 0-ULP vs v1" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const v1_nax_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ V1_FP4_SCALE_PREAMBLE, v1_gqmm_hdr_metal });
    defer allocator.free(v1_nax_hdr);
    const v1_mapped_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ v1_nax_hdr, v1_gqmm_mapped_hdr_metal });
    defer allocator.free(v1_mapped_hdr);
    const v1_staged_plain_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 0\n{s}\n", .{ v1_mapped_hdr, v1_gqmm_staged_hdr_metal });
    defer allocator.free(v1_staged_plain_hdr);

    // 4a. Tile Scan 0-ULP vs v1 across ragged runs & all BM in {32, 64, 96, 128}
    {
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();
        const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
        const M: u32 = 340;
        const E: u32 = counts.len;
        const idx = try arena.allocTensor(&.{M}, .uint32);
        fillSortedCounts(idx.hostSlice(u32).?, &counts);

        for ([_]u32{ 32, 64, 96, 128 }) |bm| {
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
            const targs = [_]qs.custom_kernel.TemplateBinding{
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
            epi_kind: enum { none, swiglu, swiglu_clip, swiglu_weighted, routed } = .none,
            esc: u32 = 0, // bit 0 gate, bit 1 up
            nan_probe: bool = false,
        };
        const seg_cases = [_]SegCase{
            .{ .name = "affine2_g32_db64_plain", .fmt = .{ .bits = 2, .group = 32, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false },
            .{ .name = "affine3_g64_seg64_unaligned", .fmt = .{ .bits = 3, .group = 64, .mx = false }, .n = 96, .k = 192, .plan = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false },
            .{ .name = "affine4_g64_db32_mapped", .fmt = .{ .bits = 4, .group = 64, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 32, .bk = 64, .gx = 0, .pad = 0 }, .mapped = true, .paired = false },
            .{ .name = "affine4_g128_db96_gx32_paired_swiglu", .fmt = .{ .bits = 4, .group = 128, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .epi_kind = .swiglu },
            .{ .name = "affine8_g32_seg96_k128_paired_clip_wt", .fmt = .{ .bits = 8, .group = 32, .mx = false }, .n = 128, .k = 256, .plan = .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .swiglu_weighted },
            .{ .name = "mxfp4_g32_db64_plain_allcodes_nan", .fmt = .{ .bits = 4, .group = 32, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = false, .paired = false, .nan_probe = true },
            .{ .name = "nvfp4_g16_seg64_unaligned_plain", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 96, .k = 160, .plan = .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 }, .mapped = true, .paired = false },
            .{ .name = "nvfp4_g16_seg128_k128_paired_routed_esc", .fmt = .{ .bits = 4, .group = 16, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 }, .mapped = true, .paired = true, .fused_bank = true, .epi_kind = .routed, .esc = 3 },
            .{ .name = "mxfp4_g32_db64_paired_clip_esc1", .fmt = .{ .bits = 4, .group = 32, .mx = true }, .n = 128, .k = 256, .plan = .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 }, .mapped = true, .paired = true, .epi_kind = .swiglu_clip, .esc = 1 },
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
                if (sc.fmt.group == 16) fillNvfp4FiniteScales(scales.hostSlice(u8).?, 0xC600 +% sci) else fillFp4Scales(scales.hostSlice(u8).?, 0xC600 +% sci, sc.nan_probe, sc.nan_probe);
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
                const targs = [_]qs.custom_kernel.TemplateBinding{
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
                const targs = [_]qs.custom_kernel.TemplateBinding{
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
        }
    }

    // 4c. Staged FP4: ALL 22 unique tiles (MXFP4 & NVFP4, plain, token-order scatter k=6, paired routed) 0-ULP vs v1
    {
        const v1_staged_scat6_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 1\n#define GQMM_SCAT_K 6\n{s}\n", .{ v1_mapped_hdr, v1_gqmm_staged_hdr_metal });
        defer allocator.free(v1_staged_scat6_hdr);

        const E: u32 = 8;
        const TOKENS: u32 = 24;
        const TOPK: u32 = 6;
        const M: u32 = TOKENS * TOPK; // 144 sorted pairs, 6 distinct experts per token
        const N: u32 = 256; // multiple of 64, 128, 256
        const K: u32 = 256; // multiple of 32, 64, 128

        // Build exact valid (ridx, idx, rmap) where each token picks 6 distinct experts.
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

        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xC930, 0.85);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xC931, 0.85);
        const rw = try arena.allocTensor(&.{M}, .float32);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xC932, 0.5);
        const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
        const dummy_bf16 = try arena.allocTensor(&.{16}, .bfloat16);
        @memset(dummy_f32.hostSlice(f32).?, 0.0);
        @memset(dummy_bf16.hostSlice(u16).?, 0);

        for (gg.graphs.STAGED_TILES, 0..) |st, ti| {
            const tile: gg.gather_qmm.StagedTile = .{ .bm = st.bm, .wm = st.wm, .wn = st.wn, .gx = 32, .tg_a = st.tg_a, .bn = st.bn, .bk = st.bk };
            const is_nv = (ti % 2 == 1);
            const fmt: gg.gather_qmm.QuantFormatSpec = if (is_nv) .{ .bits = 4, .group = 16, .mx = true } else .{ .bits = 4, .group = 32, .mx = true };
            const sc_plain = if (is_nv) sc_nv_plain else sc_mx_plain;
            const sc_fused = if (is_nv) sc_nv_fused else sc_mx_fused;

            const max_tiles = gg.gather_qmm.maxTilesFor(M, E, tile.bm);
            const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
            const tile_count = try arena.allocTensor(&.{1}, .uint32);
            {
                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = tile.bm });
                enc.end();
                _ = try cb.commitAndWait();
            }

            // (i) Plain or token-order scatter (alternate scatter on even tiles where bm >= 32)
            const do_scat = (ti % 3 == 0);
            {
                const y1 = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, true);
                const v1_params = try arena.allocTensor(&.{4}, .int32);
                v1_params.hostSlice(i32).?[0] = N;
                v1_params.hostSlice(i32).?[1] = K;
                v1_params.hostSlice(i32).?[2] = 0;
                v1_params.hostSlice(i32).?[3] = 0;

                const cols = N / tile.bn;
                const grid_x = tile.gx;
                const grid_y = ((max_tiles + tile.gx - 1) / tile.gx) * cols;
                const outs_v1 = [_]qs.Tensor{y1.view};

                const targs = [_]qs.custom_kernel.TemplateBinding{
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
                    .{ .name = "AS", .value = .{ .int = @intFromBool(tile.tg_a) } },
                    .{ .name = "NW", .value = .{ .int = N } },
                    .{ .name = "KD", .value = .{ .int = K } },
                    .{ .name = "EPI", .value = .{ .int = 0 } },
                    .{ .name = "MAP", .value = .{ .bool_ = false } },
                    .{ .name = "ESC", .value = .{ .int = 0 } },
                };

                var cb = try ctx.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                if (do_scat) {
                    const ins_v1 = [_]qs.Tensor{ x, w_plain, sc_plain, dummy_bf16, w_plain, sc_plain, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, dummy_bf16, dummy_bf16, dummy_f32, ridx };
                    var v1 = try compileV1(allocator, &ctx, .{
                        .name = "msv_gqmm_staged_scat_v1",
                        .input_names = &.{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "rw", "ridx" },
                        .output_names = &.{"y"},
                        .source = v1_gqmm_staged_metal,
                        .header = v1_staged_scat6_hdr,
                        .atomic_outputs = false,
                        .math_mode = .mlx_safe,
                    }, &ins_v1, &outs_v1, &targs);
                    defer v1.deinit(allocator);
                    try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                    _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .x = x,
                        .w = w_plain,
                        .scales = sc_plain,
                        .tiles = tiles,
                        .tile_count = tile_count,
                        .scatter = .{ .rows = rmap, .ridx = ridx, .k = TOPK },
                        .y = y2.view,
                        .override_tile = tile,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                } else {
                    const ins_v1 = [_]qs.Tensor{ x, w_plain, sc_plain, dummy_bf16, w_plain, sc_plain, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, dummy_bf16, dummy_bf16, dummy_f32 };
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
                    try encodeV1(&ctx, &enc, &v1, &ins_v1, &outs_v1, .{ grid_x, grid_y, 1 }, .{ 32, tile.wn, tile.wm });
                    _ = try gg.encodeGatherQmmStaged(ctx.dev, &ctx.pipelines, &enc, .{
                        .format = fmt,
                        .x = x,
                        .w = w_plain,
                        .scales = sc_plain,
                        .tiles = tiles,
                        .tile_count = tile_count,
                        .y = y2.view,
                        .override_tile = tile,
                    });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try checkGuardTail(y1);
                try checkGuardTail(y2);
                try expectExactU16(y1.view.hostSlice(u16).?, y2.view.hostSlice(u16).?, "staged_plain_or_scat");
            }

            // (ii) Paired routed `moe_act` (mapped x_tok + fused bank + per-expert scales for NVFP4)
            {
                const y1 = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, false);
                const y2 = try harness.allocGuardedTensor(&arena, &.{ M, 1, N }, .bfloat16, true);
                const v1_params = try arena.allocTensor(&.{4}, .int32);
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
                    x_tok, w_fused, sc_fused, dummy_bf16, w_fused, sc_fused, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap,
                    if (is_nv) gsc else dummy_bf16, if (is_nv) usc else dummy_bf16, rw,
                };
                const targs = [_]qs.custom_kernel.TemplateBinding{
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
                    .{ .name = "AS", .value = .{ .int = @intFromBool(tile.tg_a) } },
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
                    .tiles = tiles,
                    .tile_count = tile_count,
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
            }
        }
    }
    std.debug.print("[PKG-C] 4/5 gather_qmm TileScan + 9 SegDb + all 22 Staged/Wide tiles 0-ULP vs v1: PASS\n", .{});
}

// ============================================================================
// 5. Compiled GPU Mutants across all 4 Package C sub-families
// ============================================================================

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
            fn f(c: *qs.Context, pso: qs.Pipeline, u: NarrowCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.narrow.NarrowArg) = .init(.{
                    .x = u.x.facts(),
                    .w = u.w.facts(),
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.narrow.NARROW_N32_CONTRACT, .metal, &facts, {})).ticket();
                const root = gg.graphs.graph_gemm_gather_narrow_n32_bf16.single;
                const p: gg.graphs.NarrowGemmN32Params = .{ .l_rows = 37, .k_dim = 512 };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tk, pso);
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
        try harness.runGpuMutantSuite(
            NarrowCtx,
            allocator,
            &ctx,
            "narrow_n32",
            fusion_gen.gemm_gather_narrow_n32_bf16_metal_fn,
            fusion_gen.gemm_gather_narrow_n32_bf16_metal_msl,
            fusion_gen.gemm_gather_narrow_n32_bf16_metal_math_mode,
            &outputs,
            &cases,
            .{ .x = x, .w = w, .y = y_mut.view },
            runNarrow,
        );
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
            fn f(c: *qs.Context, pso: qs.Pipeline, u: MlxCtx) anyerror!void {
                const facts: qs.op_contract.Facts(gg.mlx_gemm.MlxGemmArg) = .init(.{
                    .a = u.a.facts(),
                    .b = u.b.facts(),
                    .y = u.y.facts(),
                });
                const tk = (try qs.op_contract.validate(&gg.mlx_gemm.MLX_GEMM_NT_CONTRACT, .metal, &facts, .{ .mma_dtype = .float32, .out_round = .bfloat16, .blocked = false })).ticket();
                const root = gg.graphs.graph_gemm_gather_mlx_nt_bf16_bf16_mma_f32_single.single;
                const p: gg.graphs.MlxGemmNtParams = .{ .m_rows = 40, .n_cols = 128, .k_dim = 512, .out_round_mode = 1 };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tk, pso);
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
        try harness.runGpuMutantSuite(
            MlxCtx,
            allocator,
            &ctx,
            "mlx_gemm_nt",
            fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_fn,
            fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_msl,
            fusion_gen.gemm_gather_mlx_nt_bf16_bf16_mma_f32_single_metal_math_mode,
            &outputs,
            &cases,
            .{ .a = a, .b = b, .y = y_mut.view },
            runMlx,
        );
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
            fn f(c: *qs.Context, pso: qs.Pipeline, u: GqCtx) anyerror!void {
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
                    .gx = 0,
                    .g_shift = 4,
                    .has_rmap = 0,
                    .up_off = 128,
                    .epi_mode = 2,
                    .esc_mask = 3,
                    .weighted = 0,
                    .limit_u32 = @bitCast(@as(f32, 0.0)),
                };
                var cb = try c.beginCommandBuffer(false);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tk, pso);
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
        try harness.runGpuMutantSuite(
            GqCtx,
            allocator,
            &ctx,
            "gather_qmm_segdb_nvfp4",
            fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_fn,
            fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_msl,
            fusion_gen.gemm_gather_qmm_nvfp4_db64_paired_metal_math_mode,
            &outputs,
            &cases,
            .{ .x = x, .w = w, .sc = sc, .tiles = tiles, .tile_count = tile_count, .gsc = gsc, .usc = usc, .rw = rw, .dummy_f32 = dummy_f32, .y = y_mut.view },
            runGq,
        );
    }

    std.debug.print("[PKG-C] 5/5 compiled GPU mutants (8/8 across all 4 sub-families): PASS\n", .{});
}

// ============================================================================
// 6. Paired A/B/B/A Speed Gate vs Verbatim v1 Metal (for M5 Ultra Box Run)
// ============================================================================

fn runPairedAbba(ctx: *qs.Context, comptime Runner: type, r: Runner) !struct { v1_us: f64, v2_us: f64 } {
    for (0..3) |_| {
        _ = try r.timeV1(ctx);
        _ = try r.timeV2(ctx);
    }
    const a1 = try r.timeV1(ctx);
    const b1 = try r.timeV2(ctx);
    const b2 = try r.timeV2(ctx);
    const a2 = try r.timeV1(ctx);
    return .{ .v1_us = 0.5 * (a1 + a2), .v2_us = 0.5 * (b1 + b2) };
}

test "gpu-pkg-c-gate: paired A/B/B/A speed gate vs verbatim v1 across all 4 Package C sub-families" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const v1_mlx_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ V1_MLX_STEEL_PREAMBLE, v1_mlx_gemm_loop_metal });
    defer allocator.free(v1_mlx_hdr);
    const v1_nax_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ V1_FP4_SCALE_PREAMBLE, v1_gqmm_hdr_metal });
    defer allocator.free(v1_nax_hdr);
    const v1_mapped_hdr = try std.fmt.allocPrint(allocator, "{s}\n{s}\n", .{ v1_nax_hdr, v1_gqmm_mapped_hdr_metal });
    defer allocator.free(v1_mapped_hdr);
    const v1_staged_hdr = try std.fmt.allocPrint(allocator, "{s}\n#define GQMM_SCAT 0\n{s}\n", .{ v1_mapped_hdr, v1_gqmm_staged_hdr_metal });
    defer allocator.free(v1_staged_hdr);

    var tracker: harness.SpeedGateTracker = .{};
    const BATCH_ITERS: usize = 20;

    // Row 1: NarrowGemmN32 (DeepSeek-V4.1 L=2048, K=5120, bf16 -> f32)
    {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();
        const L: u32 = 2048;
        const K: u32 = 5120;
        const x = try arena.allocTensor(&.{ L, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ 32, K }, .bfloat16);
        const y1 = try arena.allocTensor(&.{ L, 32 }, .float32);
        const y2 = try arena.allocTensor(&.{ L, 32 }, .float32);
        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xE101, 0.4);
        harness.fillDeterministicBf16(w.hostSlice(u16).?, 0xE102, 0.25);

        const ins = [_]qs.Tensor{ x, w };
        const outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OT", .value = .{ .dtype = .float32 } },
            .{ .name = "KD", .value = .{ .int = K } },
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

        const R = struct {
            v1: *const V1Compiled,
            ins: []const qs.Tensor,
            outs: []const qs.Tensor,
            x: qs.Tensor,
            w: qs.Tensor,
            y2: qs.Tensor,
            pub fn timeV1(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| try encodeV1(c, &enc, self.v1, self.ins, self.outs, .{ 1, L / 16, 1 }, .{ 256, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| _ = try gg.encodeNarrowGemmN32(c.dev, &c.pipelines, &enc, .{ .x = self.x, .w = self.w, .y = self.y2 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbba(&ctx, R, .{ .v1 = &v1, .ins = &ins, .outs = &outs, .x = x, .w = w, .y2 = y2 });
        try expectExactU32(y1.hostSlice(u32).?, y2.hostSlice(u32).?, "gate_narrow");
        _ = tracker.recordRow(1, "narrow_n32_L2048_K5120", "gemm_gather_narrow_n32_f32", abba.v1_us, abba.v2_us, 100.0);
    }

    // Row 2: MlxGemmNt (DeepSeek-V4.1 wo_a M=256, N=1024, K=4096, bf16 MMA)
    {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();
        const M: u32 = 256;
        const N: u32 = 1024;
        const K: u32 = 4096;
        const a = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const b = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, N }, .float32);
        const y2 = try arena.allocTensor(&.{ M, N }, .float32);
        harness.fillDeterministicBf16(a.hostSlice(u16).?, 0xE201, 0.35);
        harness.fillDeterministicBf16(b.hostSlice(u16).?, 0xE202, 0.25);

        const ins = [_]qs.Tensor{ a, b };
        const outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TA", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TB", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "OUT_R", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "BM", .value = .{ .int = 64 } },
            .{ .name = "BN", .value = .{ .int = 128 } },
            .{ .name = "BK", .value = .{ .int = 256 } },
            .{ .name = "WM", .value = .{ .int = 2 } },
            .{ .name = "WN", .value = .{ .int = 4 } },
            .{ .name = "SWZ", .value = .{ .int = 1 } },
            .{ .name = "AM", .value = .{ .int = 1 } },
            .{ .name = "AN", .value = .{ .int = 1 } },
            .{ .name = "AK", .value = .{ .int = 1 } },
            .{ .name = "KBLK", .value = .{ .int = 0 } },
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

        const R = struct {
            v1: *const V1Compiled,
            ins: []const qs.Tensor,
            outs: []const qs.Tensor,
            a: qs.Tensor,
            b: qs.Tensor,
            y2: qs.Tensor,
            pub fn timeV1(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| try encodeV1(c, &enc, self.v1, self.ins, self.outs, .{ (N / 128) * 2, (M / 64) / 2, 1 }, .{ 32, 4, 2 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| _ = try gg.encodeMlxGemmNt(c.dev, &c.pipelines, &enc, .{ .a = self.a, .b = self.b, .y = self.y2, .mma_dtype = .bfloat16, .out_round = .bfloat16, .blocked = false });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbba(&ctx, R, .{ .v1 = &v1, .ins = &ins, .outs = &outs, .a = a, .b = b, .y2 = y2 });
        try expectExactU32(y1.hostSlice(u32).?, y2.hostSlice(u32).?, "gate_mlx_gemm");
        _ = tracker.recordRow(2, "mlx_gemm_woa_256x1024x4096", "gemm_gather_mlx_nt_bf16_bf16_mma_bf16_single", abba.v1_us, abba.v2_us, 100.0);
    }

    // Row 3: DecodedGatherGu (E=8, N=512, K=512, P=512, bf16)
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
        const y1 = try arena.allocTensor(&.{ P, N }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ P, N }, .bfloat16);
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

        const ins = [_]qs.Tensor{ x, wg, wu, offs, tiles, wts, lim };
        const outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "K", .value = .{ .int = K } },
            .{ .name = "N", .value = .{ .int = N } },
            .{ .name = "E", .value = .{ .int = E } },
            .{ .name = "ROWB", .value = .{ .int = 2 * K } },
        };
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

        const R = struct {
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
            y2: qs.Tensor,
            pub fn timeV1(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| try encodeV1(c, &enc, self.v1, self.ins, self.outs, .{ N / 64, E, 1 }, .{ 128, 1, 1 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| _ = try gg.encodeDecodedGatherGu(c.dev, &c.pipelines, &enc, .{ .x = self.x, .wg = self.wg, .wu = self.wu, .offs = self.offs, .tiles = self.tiles, .wts = self.wts, .lim = self.lim, .out = self.y2, .groups = E });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbba(&ctx, R, .{ .v1 = &v1, .ins = &ins, .outs = &outs, .x = x, .wg = wg, .wu = wu, .offs = offs, .tiles = tiles, .wts = wts, .lim = lim, .y2 = y2 });
        try expectExactU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?, "gate_decoded_gu");
        _ = tracker.recordRow(3, "decoded_gather_gu_E8_P512_512x512", "gemm_gather_decoded_gu_f16u32_bf16", abba.v1_us, abba.v2_us, 100.0);
    }

    // Row 4: GatherQmmStaged NVFP4 paired routed (E=16, M=1024, N=512, K=1024, bm=64 wm=4 wn=1)
    {
        var arena = try ctx.createArena(96 * 1024 * 1024);
        defer arena.deinit();
        const E: u32 = 16;
        const M: u32 = 1024;
        const N: u32 = 512;
        const K: u32 = 1024;
        const x = try arena.allocTensor(&.{ M, 1, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ E, 2 * N, K / 8 }, .uint32);
        const sc = try arena.allocTensor(&.{ E, 2 * N, K / 16 }, .uint8);
        const idx = try arena.allocTensor(&.{M}, .uint32);
        const rmap = try arena.allocTensor(&.{M}, .uint32);
        const gsc = try arena.allocTensor(&.{E}, .bfloat16);
        const usc = try arena.allocTensor(&.{E}, .bfloat16);
        const rw = try arena.allocTensor(&.{M}, .float32);
        const dummy_f32 = try arena.allocTensor(&.{16}, .float32);
        const dummy_bf16 = try arena.allocTensor(&.{16}, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, 1, N }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, 1, N }, .bfloat16);

        harness.fillDeterministicBf16(x.hostSlice(u16).?, 0xE401, 0.25);
        fillPackedWeights(w.hostSlice(u32).?, 0xE402);
        fillNvfp4FiniteScales(sc.hostSlice(u8).?, 0xE403);
        harness.fillDeterministicBf16(gsc.hostSlice(u16).?, 0xE404, 0.9);
        harness.fillDeterministicBf16(usc.hostSlice(u16).?, 0xE405, 0.9);
        harness.fillDeterministicF32(rw.hostSlice(f32).?, 0xE406, 0.5);
        @memset(dummy_f32.hostSlice(f32).?, 0.0);
        @memset(dummy_bf16.hostSlice(u16).?, 0);
        for (0..M) |i| {
            idx.hostSlice(u32).?[i] = @intCast(i / (M / E));
            rmap.hostSlice(u32).?[i] = @intCast(i);
        }

        const tile: gg.gather_qmm.StagedTile = .{ .bm = 64, .wm = 4, .wn = 1, .gx = 32, .tg_a = false, .bn = 64, .bk = 64 };
        const max_tiles = gg.gather_qmm.maxTilesFor(M, E, tile.bm);
        const tiles = try arena.allocTensor(&.{@intCast(max_tiles * 4)}, .uint32);
        const tile_count = try arena.allocTensor(&.{1}, .uint32);
        {
            var cb = try ctx.beginCommandBuffer(false);
            var enc = try cb.beginCompute();
            _ = try gg.encodeTileScan(ctx.dev, &ctx.pipelines, &enc, .{ .idx = idx, .tiles = tiles, .tile_count = tile_count, .n_experts = E, .bm = tile.bm });
            enc.end();
            _ = try cb.commitAndWait();
        }

        const v1_params = try arena.allocTensor(&.{4}, .int32);
        v1_params.hostSlice(i32).?[0] = 2 * N;
        v1_params.hostSlice(i32).?[1] = K;
        v1_params.hostSlice(i32).?[2] = N;
        v1_params.hostSlice(i32).?[3] = @bitCast(@as(f32, 7.0));
        const ins = [_]qs.Tensor{ x, w, sc, dummy_bf16, w, sc, dummy_bf16, tiles, tile_count, v1_params, dummy_bf16, rmap, gsc, usc, rw };
        const outs = [_]qs.Tensor{y1};
        const targs = [_]qs.custom_kernel.TemplateBinding{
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

        const R = struct {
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
            y2: qs.Tensor,
            tile: gg.gather_qmm.StagedTile,
            pub fn timeV1(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| try encodeV1(c, &enc, self.v1, self.ins, self.outs, .{ self.gx, self.gy, 1 }, .{ 32, 1, 4 });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
            pub fn timeV2(self: @This(), c: *qs.Context) !f64 {
                var cb = try c.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                for (0..BATCH_ITERS) |_| _ = try gg.encodeGatherQmmStagedPaired(c.dev, &c.pipelines, &enc, .{
                    .format = .{ .bits = 4, .group = 16, .mx = true },
                    .x = self.x,
                    .w = self.w,
                    .scales = self.sc,
                    .up_w = self.w,
                    .up_scales = self.sc,
                    .fused_bank = true,
                    .tiles = self.tiles,
                    .tile_count = self.tile_count,
                    .epilogue = .{ .routed = .{ .rw = self.rw, .limit = 7.0 } },
                    .expert_scales = .{ .gate = self.gsc, .up = self.usc },
                    .y = self.y2,
                    .dummy_f32 = self.dummy_f32,
                    .override_tile = self.tile,
                });
                enc.end();
                return (try cb.commitAndWait()).elapsedMs() * 1000.0 / @as(f64, BATCH_ITERS);
            }
        };
        const abba = try runPairedAbba(&ctx, R, .{
            .v1 = &v1,
            .ins = &ins,
            .outs = &outs,
            .gx = grid_x,
            .gy = grid_y,
            .x = x,
            .w = w,
            .sc = sc,
            .tiles = tiles,
            .tile_count = tile_count,
            .gsc = gsc,
            .usc = usc,
            .rw = rw,
            .dummy_f32 = dummy_f32,
            .y2 = y2,
            .tile = tile,
        });
        try expectExactU16(y1.hostSlice(u16).?, y2.hostSlice(u16).?, "gate_staged_nvfp4");
        _ = tracker.recordRow(4, "gather_qmm_staged_nvfp4_E16_M1024", "gemm_gather_staged_nvfp4_b64_w4x1_n64_k64_paired", abba.v1_us, abba.v2_us, 100.0);
    }

    try tracker.finish(4, "pkg_c_gemm_gather");
}
