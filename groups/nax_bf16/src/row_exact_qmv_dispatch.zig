// SPDX-License-Identifier: Apache-2.0
//! Fail-closed OpContract dispatcher for `RowExactAffineQmvCore` (oQ4e Q8-G64 & Q6-G64).
//!
//! Covers 1..16 rows with 0-ULP 1-row `qmv_fast` equivalence:
//!   - `encodeQ8G64`       : single Q8-G64 matrix (`out_proj`, `o_proj`, etc.) -> BF16
//!   - `encodeGroup4Q8G64` : 4 same-input Q8-G64 matrices in one launch (GDN `qkv/z/b/a`, Attn `q/k/v/idx_qk`)
//!   - `encodeQ6G64`       : single Q6-G64 matrix (`lm_head`) -> BF16 or BF16-rounded F32

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const rq = @import("row_exact_qmv_graphs.zig");

const op_contract = qs.op_contract;

pub const RowExactSingleParams = rq.RowExactSingleParams;
pub const RowExactGroup4Params = rq.RowExactGroup4Params;

pub const DispatchResult = struct {
    grid: [3]u32,
    tg: [3]u32,
    max_tg_threads: u32,
};

pub const DispatchError = qs.Error || op_contract.Error || error{
    UnsupportedShape,
    OccupancyFloorViolated,
};

pub const Route = enum(u8) { metal };

/// Single-owner contract row ceiling for row-exact affine QMV (`1..16` rows).
pub const MAX_ROWS: u32 = 16;
/// Max rows accepted by single-matrix row-exact Q8-G64 / Q6-G64 (`encodeQ8G64` / `encodeQ6G64`).
pub const SINGLE_MAX_ROWS: u32 = MAX_ROWS;
/// Max rows accepted by 4-matrix Group4 row-exact Q8-G64 (`encodeGroup4Q8G64`).
pub const GROUP4_MAX_ROWS: u32 = MAX_ROWS;
/// Max rows with `(k_dim, n0..n3)` function-constant specialization in Group4 Q8-G64
/// (`M = 1` only; `M = 2..16` Group4 pipelines stay runtime-param).
pub const GROUP4_FC_MAX_ROWS: u32 = 1;

pub const SingleSpec = struct {
    x_in: qs.Tensor,
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
    y_out: qs.Tensor,
};

pub const MatrixWeights = struct {
    w_q: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
};

pub const Group4Spec = struct {
    x_in: qs.Tensor,
    m0: MatrixWeights,
    m1: MatrixWeights,
    m2: MatrixWeights,
    m3: MatrixWeights,
    y0: qs.Tensor,
    y1: qs.Tensor,
    y2: qs.Tensor,
    y3: qs.Tensor,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing buffer slot: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime fusion.params.deriveRootAbiLayout(root, .metal).params_buffer_index;
}

pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const list = [_]qs.KernelBundle{
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_math_mode },
            .{ .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_fn, .msl_source = gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_msl, .math_mode = gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_math_mode },
        };
    };
    return &S.list;
}

// ── Single-matrix OpContract ────────────────────────────────────────────────

const SingleArg = enum(u8) { x_in, w_q, scales, biases, y_out };
const SingleDims = struct { m: u32, n: u32, k: u32, f32_out: bool };

fn validateSingle(comptime bits: u32) fn (*const op_contract.Facts(SingleArg), void) op_contract.Error!op_contract.Need(SingleArg, SingleDims) {
    return struct {
        fn run(facts: *const op_contract.Facts(SingleArg), _: void) op_contract.Error!op_contract.Need(SingleArg, SingleDims) {
            const xf = facts.get(.x_in) orelse return error.InvalidShape;
            const wf = facts.get(.w_q) orelse return error.InvalidShape;
            const sf = facts.get(.scales) orelse return error.InvalidShape;
            const bf = facts.get(.biases) orelse return error.InvalidShape;
            const yf = facts.get(.y_out) orelse return error.InvalidShape;

            const m = try op_contract.checkedPosDimU32(xf.shape[0]);
            const k = try op_contract.checkedPosDimU32(xf.shape[1]);
            const n = try op_contract.checkedPosDimU32(wf.shape[0]);
            if (m > SINGLE_MAX_ROWS or k < 256 or (k % 256) != 0 or k > (1 << 27)) return error.InvalidShape;
            const w_cols: u32 = (k * bits) / 32;
            if (wf.shape[1] != w_cols) return error.InvalidShape;
            if (sf.shape[0] != n or sf.shape[1] != k / 64) return error.InvalidShape;
            if (bf.shape[0] != n or bf.shape[1] != k / 64) return error.InvalidShape;
            if (yf.shape[0] != m or yf.shape[1] != n) return error.InvalidShape;

            // Fail-closed vector load/store alignment guards:
            //   - `x_in`: 16B (`uint4` in `load_x8`)
            //   - `w_q`:  8B for Q8 (`uint2` in `decode_w8`), 4B for Q6 (`.uint32` element alignment via `op_contract` #2017)
            //   - `scales`/`biases`: 2B (`bfloat`)
            //   - `y_out`: 8B for BF16 (`vec<bfloat,2/4>`), 16B for F32 (`float4`)
            const w_align: usize = if (bits == 8) 8 else 4;
            const y_align: usize = if (yf.dtype == .float32) 16 else 8;
            if ((xf.byte_offset % 16) != 0) return error.InvalidShape;
            if ((wf.byte_offset % w_align) != 0) return error.InvalidShape;
            if ((sf.byte_offset % 2) != 0 or (bf.byte_offset % 2) != 0) return error.InvalidShape;
            if ((yf.byte_offset % y_align) != 0) return error.InvalidShape;

            const mk = try op_contract.checkedMulU64(m, k);
            const nw = try op_contract.checkedMulU64(n, w_cols);
            const nsb = try op_contract.checkedMulU64(n, k / 64);
            const mn = try op_contract.checkedMulU64(m, n);
            return .{
                .dims = .{ .m = m, .n = n, .k = k, .f32_out = yf.dtype == .float32 },
                .elems = .init(.{ .x_in = mk, .w_q = nw, .scales = nsb, .biases = nsb, .y_out = mn }),
            };
        }
    }.run;
}

const SINGLE_Q8_CONTRACT: op_contract.OpContract(SingleArg, Route, void, SingleDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_fn,
    } }),
    .dims = validateSingle(8),
};

const BF16_OR_F32 = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 });

const SINGLE_Q6_CONTRACT: op_contract.OpContract(SingleArg, Route, void, SingleDims) = .{
    .args = .init(.{
        .x_in = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .w_q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .scales = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .biases = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .y_out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = BF16_OR_F32, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_fn,
        gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_fn,
    } }),
    .dims = validateSingle(6),
};

pub fn buildQ8G64FnConstants(n_dim: u32, k_dim: u32) qs.Error!qs.FnConstants {
    const root = rq.graph_q8_g64_r1_rps1_bf16.single;
    comptime {
        const roots = [_]fusion.tree.Root{
            rq.graph_q8_g64_r1_rps1_bf16.single,
            rq.graph_q8_g64_r1_rps4_bf16.single,
            rq.graph_q8_g64_r2_rps2_bf16.single,
            rq.graph_q8_g64_r4_rps2_bf16.single,
            rq.graph_q8_g64_r5_rps2_bf16.single,
            rq.graph_q8_g64_r6_rps2_bf16.single,
            rq.graph_q8_g64_r7_rps2_bf16.single,
            rq.graph_q8_g64_r8_rps2_bf16.single,
        };
        for (roots) |r| {
            if (fusion.params.hasFnConst(r, "m_dim")) {
                @compileError("RowExactAffineQmvCore must never mark m_dim as a function constant");
            }
            if (fusion.params.fnConstSlot(r, "n_dim") != 0 or fusion.params.fnConstSlot(r, "k_dim") != 1) {
                @compileError("RowExactAffineQmvCore Q8 fn_const_params slot mismatch");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "n_dim", &fc, n_dim);
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    return fc;
}

pub const RowFamily = union(enum) {
    /// `n_dim`, the output columns.
    q8_single: u32,
    q8_group4,
    q6_single,
    bf16,
};

/// The fewest output columns with which a single Q8-G64 matrix runs a kernel of 5 to 8 rows at 9 to 15
/// rows. Timed with `K = 2048`: 2048 columns gain 2 to 13 %, 512 columns lose 4 to 21 %. Between them
/// nothing is timed, so those shapes keep the kernel of 4 rows.
const Q8_SINGLE_MANY_ROWS_MIN_N = 2048;

/// Rows per threadgroup of the row-exact kernel that serves `m_rows` (`1..16`): the faster form in
/// paired timing on an M5 Ultra with weights larger than the cache. A kernel of 5 rows and more takes
/// fewer passes over the weights than the one of 4 but owns 2 columns instead of 4. So it wins where
/// it saves a pass at 9 to 14 rows, and at 8 and 16 rows the kernel of 4 beats the one of 8, except for
/// the LM head (Q6), which is limited by memory. The router (BF16) keeps 4 for 13 to 15 rows, and a
/// single Q8 matrix with few columns keeps 4 from 9 rows on.
pub fn kernelRowsForM(family: RowFamily, m_rows: u32) u32 {
    if (family == .q8_single and family.q8_single < Q8_SINGLE_MANY_ROWS_MIN_N and m_rows > 8) return 4;
    return switch (m_rows) {
        1, 2, 5, 6 => m_rows,
        3 => if (family == .q6_single) 3 else 4,
        7 => if (family == .bf16) 4 else 7,
        8, 16 => if (family == .q6_single) 8 else 4,
        9, 10 => 5,
        11, 12 => 6,
        13, 14 => if (family == .bf16) 4 else 7,
        15 => if (family == .q8_single or family == .q6_single) 8 else 4,
        else => 4,
    };
}

/// For each single Q8-G64 kernel, the smallest served row count that runs it. A model that calls
/// `encodeQ8G64Fc` with any row count runs `prewarmQ8G64Fc` for each of these at load. A matrix with
/// fewer than `Q8_SINGLE_MANY_ROWS_MIN_N` columns never runs the kernel of 8 rows, so for it the last
/// row count prepares the kernel of 4 rows once more and adds no pipeline.
pub const Q8G64_KERNEL_ROWS = blk: {
    var kernels: []const u32 = &.{};
    var served: []const u32 = &.{};
    for (1 .. SINGLE_MAX_ROWS + 1) |m| {
        const r = kernelRowsForM(.{ .q8_single = Q8_SINGLE_MANY_ROWS_MIN_N }, m);
        if (std.mem.indexOfScalar(u32, kernels, r) != null) continue;
        kernels = kernels ++ &[_]u32{r};
        served = served ++ &[_]u32{m};
    }
    break :blk served[0..served.len].*;
};

/// Single owner for the M=1 single-matrix Q8-G64 column-tile width (`RPS in {1, 4}`) used by BOTH
/// load-time `prewarmQ8G64Fc` and runtime `encodeQ8G64` / `encodeQ8G64Fc` (no second table).
/// `4` selects the verbatim `mlx-serve` 4-row-per-simdgroup exact kernel (`r1_rps4`) for shapes
/// proven faster on M5 Ultra cold DRAM (joined GDN input `12352x2048`: `-5.1%`, joined QSA
/// `q/k/v/idx` `9856x2048`: `-7.0%`); output projections (`2048x4096`: `+6.6%..+8.5%`) and
/// unmeasured shapes keep `1` (`r1_rps1`).
pub fn q8SingleM1Rps(n_dim: u32, k_dim: u32) u32 {
    if ((n_dim == 12352 or n_dim == 9856) and k_dim == 2048) {
        return 4;
    }
    return 1;
}

/// Single owner for the M=1 Group4 Q8-G64 column-tile width (`RPS in {2, 4}`) used by BOTH
/// load-time `prewarmGroup4Q8G64M1Fc` and runtime `encodeGroup4Q8G64` / `encodeGroup4Q8G64Fc`
/// (no second table). `4` selects the verbatim `mlx-serve` 4-row-per-simdgroup exact kernel
/// (`group4 r1_rps4`) for shapes proven faster on M5 Ultra cold DRAM (GDN input `-3.9%`,
/// QSA `q/k/v/idx` `-4.6%`); unmeasured shapes keep `2` (`group4 r1_rps2`).
pub fn q8Group4M1Rps(k_dim: u32, n0: u32, n1: u32, n2: u32, n3: u32) u32 {
    if (k_dim == 2048 and
        ((n0 == 8192 and n1 == 4096 and n2 == 32 and n3 == 32) or
            (n0 == 8192 and n1 == 512 and n2 == 512 and n3 == 640)))
    {
        return 4;
    }
    return 2;
}

/// Pre-compiles and caches the `(n_dim, k_dim)`-specialized single Q8-G64 Metal pipeline for
/// `m_rows` at model load so `encodeQ8G64Fc` binds via `requireAndBindSpecialized` with zero
/// request-time compilation.
pub fn prewarmQ8G64Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    m_rows: u32,
    n_dim: u32,
    k_dim: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (m_rows == 0 or m_rows > SINGLE_MAX_ROWS or n_dim == 0 or k_dim == 0 or (k_dim % 256) != 0 or k_dim > (1 << 27)) {
        return error.UnsupportedShape;
    }
    const bundle: qs.KernelBundle = switch (kernelRowsForM(.{ .q8_single = n_dim }, m_rows)) {
        1 => if (q8SingleM1Rps(n_dim, k_dim) == 4) .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_math_mode,
        } else .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_math_mode,
        },
        2 => .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_math_mode,
        },
        4 => .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_math_mode,
        },
        5 => .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_math_mode,
        },
        6 => .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_math_mode,
        },
        7 => .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_math_mode,
        },
        else => .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_math_mode,
        },
    };
    const fc = try buildQ8G64FnConstants(n_dim, k_dim);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    return pso;
}

fn launchSingle(
    comptime root: fusion.tree.Root,
    comptime rows_per_tg: u32,
    comptime rps: u32,
    comptime require_fc: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: SingleSpec,
) DispatchError!DispatchResult {
    const p: RowExactSingleParams = .{ .m_dim = v.dims.m, .n_dim = v.dims.n, .k_dim = v.dims.k };
    const tiles_n = ceilDiv(v.dims.n, 2 * rps);
    const grid: [3]u32 = if (comptime rows_per_tg == 1 and rps == 4 and fusion.params.hasFnConst(root, "n_dim"))
        .{ 1, tiles_n, 1 }
    else
        .{ 1, ceilDiv(v.dims.m, rows_per_tg), tiles_n };
    const tg: [3]u32 = .{ 32, 2, 1 };
    const pso = if (comptime require_fc and fusion.params.hasFnConst(root, "n_dim")) blk: {
        const fc = try buildQ8G64FnConstants(v.dims.n, v.dims.k);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(RowExactSingleParams, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(spec.scales, comptime bufSlot(root, "scales"));
    try enc.setTensorReadOnly(spec.biases, comptime bufSlot(root, "biases"));
    try enc.setTensor(spec.y_out, comptime bufSlot(root, "y_out"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn encodeQ8G64Impl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SingleSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(SingleArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &facts, {});
    return switch (kernelRowsForM(.{ .q8_single = v.dims.n }, v.dims.m)) {
        1 => if (q8SingleM1Rps(v.dims.n, v.dims.k) == 4)
            launchSingle(rq.graph_q8_g64_r1_rps4_bf16.single, 1, 4, require_fc, .{
                .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q8_g64_r1_rps4_bf16_metal_math_mode,
            }, dev, cache, enc, v, spec)
        else
            launchSingle(rq.graph_q8_g64_r1_rps1_bf16.single, 1, 1, require_fc, .{
                .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q8_g64_r1_rps1_bf16_metal_math_mode,
            }, dev, cache, enc, v, spec),
        2 => launchSingle(rq.graph_q8_g64_r2_rps2_bf16.single, 2, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r2_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        4 => launchSingle(rq.graph_q8_g64_r4_rps2_bf16.single, 4, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r4_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        5 => launchSingle(rq.graph_q8_g64_r5_rps2_bf16.single, 5, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r5_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        6 => launchSingle(rq.graph_q8_g64_r6_rps2_bf16.single, 6, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r6_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        7 => launchSingle(rq.graph_q8_g64_r7_rps2_bf16.single, 7, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r7_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        else => launchSingle(rq.graph_q8_g64_r8_rps2_bf16.single, 8, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q8_g64_r8_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
    };
}

/// Encodes unspecialized runtime-Params single-matrix row-exact Q8-G64 mat-vec (`1..16` rows, `K % 256 == 0`).
pub fn encodeQ8G64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SingleSpec,
) DispatchError!DispatchResult {
    return encodeQ8G64Impl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for prewarmed `(n_dim, k_dim)`-specialized single Q8-G64 mat-vec.
/// Returns `Error.PipelineNotPrepared` if `prewarmQ8G64Fc` was not called at model load; never falls back.
pub fn encodeQ8G64Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SingleSpec,
) DispatchError!DispatchResult {
    return encodeQ8G64Impl(true, dev, cache, enc, spec);
}

/// Encodes single-matrix row-exact Q6-G64 mat-vec (`lm_head`, `1..16` rows, `K % 256 == 0`).
/// Supports both BF16 output and direct BF16-rounded F32 output (0-ULP vs BF16->F32 cast).
pub fn encodeQ6G64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: SingleSpec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(SingleArg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w_q = spec.w_q.facts(),
        .scales = spec.scales.facts(),
        .biases = spec.biases.facts(),
        .y_out = spec.y_out.facts(),
    });
    const v = try op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &facts, {});
    const rows = kernelRowsForM(.q6_single, v.dims.m);
    if (v.dims.f32_out) {
        if (rows == 1) {
            return launchSingle(rq.graph_q6_g64_r1_rps4_f32.single, 1, 4, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r1_rps4_f32_metal_math_mode,
            }, dev, cache, enc, v, spec);
        }
        if (rows == 2) {
            return launchSingle(rq.graph_q6_g64_r2_rps4_f32.single, 2, 4, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r2_rps4_f32_metal_math_mode,
            }, dev, cache, enc, v, spec);
        }
        if (rows == 3) {
            return launchSingle(rq.graph_q6_g64_r3_rps4_f32.single, 3, 4, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r3_rps4_f32_metal_math_mode,
            }, dev, cache, enc, v, spec);
        }
        if (rows == 4) {
            return launchSingle(rq.graph_q6_g64_r4_rps4_f32.single, 4, 4, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r4_rps4_f32_metal_math_mode,
            }, dev, cache, enc, v, spec);
        }
        return switch (rows) {
            5 => launchSingle(rq.graph_q6_g64_r5_rps2_f32.single, 5, 2, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r5_rps2_f32_metal_math_mode,
            }, dev, cache, enc, v, spec),
            6 => launchSingle(rq.graph_q6_g64_r6_rps2_f32.single, 6, 2, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r6_rps2_f32_metal_math_mode,
            }, dev, cache, enc, v, spec),
            7 => launchSingle(rq.graph_q6_g64_r7_rps2_f32.single, 7, 2, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r7_rps2_f32_metal_math_mode,
            }, dev, cache, enc, v, spec),
            else => launchSingle(rq.graph_q6_g64_r8_rps2_f32.single, 8, 2, false, .{
                .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_q6_g64_r8_rps2_f32_metal_math_mode,
            }, dev, cache, enc, v, spec),
        };
    }
    if (rows == 1) {
        return launchSingle(rq.graph_q6_g64_r1_rps4_bf16.single, 1, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r1_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    if (rows == 2) {
        return launchSingle(rq.graph_q6_g64_r2_rps4_bf16.single, 2, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r2_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    if (rows == 3) {
        return launchSingle(rq.graph_q6_g64_r3_rps4_bf16.single, 3, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r3_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    if (rows == 4) {
        return launchSingle(rq.graph_q6_g64_r4_rps4_bf16.single, 4, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r4_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    return switch (rows) {
        5 => launchSingle(rq.graph_q6_g64_r5_rps2_bf16.single, 5, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r5_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        6 => launchSingle(rq.graph_q6_g64_r6_rps2_bf16.single, 6, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r6_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        7 => launchSingle(rq.graph_q6_g64_r7_rps2_bf16.single, 7, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r7_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        else => launchSingle(rq.graph_q6_g64_r8_rps2_bf16.single, 8, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_q6_g64_r8_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
    };
}

// ── Group4 Q8-G64 OpContract ────────────────────────────────────────────────

const Group4Arg = enum(u8) {
    x_in,
    w0,
    s0,
    b0,
    w1,
    s1,
    b1,
    w2,
    s2,
    b2,
    w3,
    s3,
    b3,
    y0,
    y1,
    y2,
    y3,
};

const Group4Dims = struct { m: u32, k: u32, n0: u32, n1: u32, n2: u32, n3: u32 };

fn validateGroup4(facts: *const op_contract.Facts(Group4Arg), _: void) op_contract.Error!op_contract.Need(Group4Arg, Group4Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    if (m > GROUP4_MAX_ROWS or k < 256 or (k % 256) != 0 or k > (1 << 27)) return error.InvalidShape;
    if ((xf.byte_offset % 16) != 0) return error.InvalidShape;
    const w_cols: u32 = k / 4;
    const g_cols: u32 = k / 64;

    var elems: std.EnumArray(Group4Arg, u64) = std.EnumArray(Group4Arg, u64).initFill(0);
    elems.set(.x_in, try op_contract.checkedMulU64(m, k));

    const checkProj = struct {
        fn one(
            f: *const op_contract.Facts(Group4Arg),
            el: *std.EnumArray(Group4Arg, u64),
            wa: Group4Arg,
            sa: Group4Arg,
            ba: Group4Arg,
            ya: Group4Arg,
            mv: u32,
            wc: u32,
            gc: u32,
        ) op_contract.Error!u32 {
            const wf = f.get(wa) orelse return error.InvalidShape;
            const sf = f.get(sa) orelse return error.InvalidShape;
            const bf = f.get(ba) orelse return error.InvalidShape;
            const yf = f.get(ya) orelse return error.InvalidShape;
            const n = try op_contract.checkedPosDimU32(wf.shape[0]);
            if (wf.shape[1] != wc) return error.InvalidShape;
            if (sf.shape[0] != n or sf.shape[1] != gc) return error.InvalidShape;
            if (bf.shape[0] != n or bf.shape[1] != gc) return error.InvalidShape;
            if (yf.shape[0] != mv or yf.shape[1] != n) return error.InvalidShape;
            if ((wf.byte_offset % 8) != 0) return error.InvalidShape;
            if ((sf.byte_offset % 2) != 0 or (bf.byte_offset % 2) != 0) return error.InvalidShape;
            if ((yf.byte_offset % 8) != 0) return error.InvalidShape;
            el.set(wa, try op_contract.checkedMulU64(n, wc));
            el.set(sa, try op_contract.checkedMulU64(n, gc));
            el.set(ba, try op_contract.checkedMulU64(n, gc));
            el.set(ya, try op_contract.checkedMulU64(mv, n));
            return n;
        }
    }.one;

    const n0 = try checkProj(facts, &elems, .w0, .s0, .b0, .y0, m, w_cols, g_cols);
    const n1 = try checkProj(facts, &elems, .w1, .s1, .b1, .y1, m, w_cols, g_cols);
    const n2 = try checkProj(facts, &elems, .w2, .s2, .b2, .y2, m, w_cols, g_cols);
    const n3 = try checkProj(facts, &elems, .w3, .s3, .b3, .y3, m, w_cols, g_cols);
    return .{
        .dims = .{ .m = m, .k = k, .n0 = n0, .n1 = n1, .n2 = n2, .n3 = n3 },
        .elems = elems,
    };
}

fn roBf16() op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}
fn roU32() op_contract.ArgContract(Route) {
    return .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}
fn woBf16() op_contract.ArgContract(Route) {
    return .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(2), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null };
}

const GROUP4_Q8_CONTRACT: op_contract.OpContract(Group4Arg, Route, void, Group4Dims) = .{
    .args = .init(.{
        .x_in = roBf16(),
        .w0 = roU32(),
        .s0 = roBf16(),
        .b0 = roBf16(),
        .w1 = roU32(),
        .s1 = roBf16(),
        .b1 = roBf16(),
        .w2 = roU32(),
        .s2 = roBf16(),
        .b2 = roBf16(),
        .w3 = roU32(),
        .s3 = roBf16(),
        .b3 = roBf16(),
        .y0 = woBf16(),
        .y1 = woBf16(),
        .y2 = woBf16(),
        .y3 = woBf16(),
    }),
    .kernels = .init(.{ .metal = &.{
        gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_fn,
        gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_fn,
    } }),
    .dims = validateGroup4,
};

pub fn buildGroup4M1FnConstants(k_dim: u32, n0: u32, n1: u32, n2: u32, n3: u32) qs.Error!qs.FnConstants {
    const root = rq.graph_group4_q8_g64_r1_rps2_bf16.single;
    comptime {
        const m1_roots = [_]fusion.tree.Root{
            rq.graph_group4_q8_g64_r1_rps2_bf16.single,
            rq.graph_group4_q8_g64_r1_rps4_bf16.single,
        };
        for (m1_roots) |mr| {
            if (fusion.params.hasFnConst(mr, "m_dim")) {
                @compileError("RowExactAffineQmvCore Group4 must never mark m_dim as a function constant");
            }
            if (fusion.params.fnConstSlot(mr, "k_dim") != 0 or
                fusion.params.fnConstSlot(mr, "n0_dim") != 1 or
                fusion.params.fnConstSlot(mr, "n1_dim") != 2 or
                fusion.params.fnConstSlot(mr, "n2_dim") != 3 or
                fusion.params.fnConstSlot(mr, "n3_dim") != 4)
            {
                @compileError("RowExactAffineQmvCore Group4 M=1 fn_const_params slot mismatch");
            }
        }
        const rt_roots = [_]fusion.tree.Root{
            rq.graph_group4_q8_g64_r2_rps4_bf16.single,
            rq.graph_group4_q8_g64_r4_rps4_bf16.single,
            rq.graph_group4_q8_g64_r5_rps2_bf16.single,
            rq.graph_group4_q8_g64_r6_rps2_bf16.single,
            rq.graph_group4_q8_g64_r7_rps2_bf16.single,
            rq.graph_group4_q8_g64_r8_rps2_bf16.single,
        };
        for (rt_roots) |rr| {
            if (fusion.params.hasFnConst(rr, "k_dim")) {
                @compileError("RowExactAffineQmvCore Group4 r2..r8 must stay runtime params");
            }
        }
    }
    var fc: qs.FnConstants = .{};
    try fusion.params.putFnConst(root, "k_dim", &fc, k_dim);
    try fusion.params.putFnConst(root, "n0_dim", &fc, n0);
    try fusion.params.putFnConst(root, "n1_dim", &fc, n1);
    try fusion.params.putFnConst(root, "n2_dim", &fc, n2);
    try fusion.params.putFnConst(root, "n3_dim", &fc, n3);
    return fc;
}

/// Pre-compiles and caches the `M=1` Group4 Q8-G64 Metal pipeline for `(k_dim, n0..n3)` at model
/// load (`r2_rps4` / `r4_rps4` stay runtime per qwen4#73 M5 Ultra proof).
pub fn prewarmGroup4Q8G64M1Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    k_dim: u32,
    n0: u32,
    n1: u32,
    n2: u32,
    n3: u32,
) DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (k_dim == 0 or (k_dim % 256) != 0 or n0 == 0 or n1 == 0 or n2 == 0 or n3 == 0) {
        return error.UnsupportedShape;
    }
    const bundle: qs.KernelBundle = if (q8Group4M1Rps(k_dim, n0, n1, n2, n3) == 4) .{
        .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_fn,
        .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_msl,
        .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_math_mode,
    } else .{
        .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_fn,
        .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_msl,
        .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_math_mode,
    };
    const fc = try buildGroup4M1FnConstants(k_dim, n0, n1, n2, n3);
    const pso = try cache.getOrCompileBundleFc(dev, bundle, &fc);
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    return pso;
}

fn launchGroup4(
    comptime root: fusion.tree.Root,
    comptime rows_per_tg: u32,
    comptime rps: u32,
    comptime require_fc: bool,
    bundle: qs.KernelBundle,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: anytype,
    spec: Group4Spec,
) DispatchError!DispatchResult {
    const p: RowExactGroup4Params = .{
        .m_dim = v.dims.m,
        .k_dim = v.dims.k,
        .n0_dim = v.dims.n0,
        .n1_dim = v.dims.n1,
        .n2_dim = v.dims.n2,
        .n3_dim = v.dims.n3,
    };
    const tiles = ceilDiv(v.dims.n0, 2 * rps) + ceilDiv(v.dims.n1, 2 * rps) + ceilDiv(v.dims.n2, 2 * rps) + ceilDiv(v.dims.n3, 2 * rps);
    const grid: [3]u32 = if (comptime rows_per_tg == 1 and rps == 4)
        .{ 1, tiles, 1 }
    else
        .{ 1, ceilDiv(v.dims.m, rows_per_tg), tiles };
    const tg: [3]u32 = .{ 32, 2, 1 };
    const pso = if (comptime require_fc and fusion.params.hasFnConst(root, "k_dim")) blk: {
        const fc = try buildGroup4M1FnConstants(v.dims.k, v.dims.n0, v.dims.n1, v.dims.n2, v.dims.n3);
        break :blk try fusion.params.requireAndBindSpecialized(root, dev, cache, enc, v.ticket(), bundle, &fc, &p);
    } else blk: {
        const pso_rt = try cache.getOrCompileBundle(dev, bundle);
        try enc.bindPipeline(v.ticket(), pso_rt);
        try enc.setValue(RowExactGroup4Params, &p, comptime paramsSlot(root));
        break :blk pso_rt;
    };
    if (pso.max_tg_threads < 64) return error.OccupancyFloorViolated;
    try enc.setTensorReadOnly(spec.x_in, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.m0.w_q, comptime bufSlot(root, "w0"));
    try enc.setTensorReadOnly(spec.m0.scales, comptime bufSlot(root, "s0"));
    try enc.setTensorReadOnly(spec.m0.biases, comptime bufSlot(root, "b0"));
    try enc.setTensorReadOnly(spec.m1.w_q, comptime bufSlot(root, "w1"));
    try enc.setTensorReadOnly(spec.m1.scales, comptime bufSlot(root, "s1"));
    try enc.setTensorReadOnly(spec.m1.biases, comptime bufSlot(root, "b1"));
    try enc.setTensorReadOnly(spec.m2.w_q, comptime bufSlot(root, "w2"));
    try enc.setTensorReadOnly(spec.m2.scales, comptime bufSlot(root, "s2"));
    try enc.setTensorReadOnly(spec.m2.biases, comptime bufSlot(root, "b2"));
    try enc.setTensorReadOnly(spec.m3.w_q, comptime bufSlot(root, "w3"));
    try enc.setTensorReadOnly(spec.m3.scales, comptime bufSlot(root, "s3"));
    try enc.setTensorReadOnly(spec.m3.biases, comptime bufSlot(root, "b3"));
    try enc.setTensor(spec.y0, comptime bufSlot(root, "y0"));
    try enc.setTensor(spec.y1, comptime bufSlot(root, "y1"));
    try enc.setTensor(spec.y2, comptime bufSlot(root, "y2"));
    try enc.setTensor(spec.y3, comptime bufSlot(root, "y3"));
    try enc.launchThreadgroups(v.ticket(), grid, tg);
    return .{ .grid = grid, .tg = tg, .max_tg_threads = pso.max_tg_threads };
}

fn encodeGroup4Q8G64Impl(
    comptime require_fc: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Group4Spec,
) DispatchError!DispatchResult {
    const facts: op_contract.Facts(Group4Arg) = .init(.{
        .x_in = spec.x_in.facts(),
        .w0 = spec.m0.w_q.facts(),
        .s0 = spec.m0.scales.facts(),
        .b0 = spec.m0.biases.facts(),
        .w1 = spec.m1.w_q.facts(),
        .s1 = spec.m1.scales.facts(),
        .b1 = spec.m1.biases.facts(),
        .w2 = spec.m2.w_q.facts(),
        .s2 = spec.m2.scales.facts(),
        .b2 = spec.m2.biases.facts(),
        .w3 = spec.m3.w_q.facts(),
        .s3 = spec.m3.scales.facts(),
        .b3 = spec.m3.biases.facts(),
        .y0 = spec.y0.facts(),
        .y1 = spec.y1.facts(),
        .y2 = spec.y2.facts(),
        .y3 = spec.y3.facts(),
    });
    const v = try op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &facts, {});
    const m = v.dims.m;
    if (m == 1) {
        if (q8Group4M1Rps(v.dims.k, v.dims.n0, v.dims.n1, v.dims.n2, v.dims.n3) == 4) {
            return launchGroup4(rq.graph_group4_q8_g64_r1_rps4_bf16.single, 1, 4, require_fc, .{
                .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_fn,
                .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_msl,
                .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16_metal_math_mode,
            }, dev, cache, enc, v, spec);
        }
        return launchGroup4(rq.graph_group4_q8_g64_r1_rps2_bf16.single, 1, 2, require_fc, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    if (m == 2) {
        return launchGroup4(rq.graph_group4_q8_g64_r2_rps4_bf16.single, 2, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r2_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    if (m <= 4) {
        return launchGroup4(rq.graph_group4_q8_g64_r4_rps4_m4_bf16.single, 4, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_m4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec);
    }
    return switch (kernelRowsForM(.q8_group4, m)) {
        4 => launchGroup4(rq.graph_group4_q8_g64_r4_rps4_bf16.single, 4, 4, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r4_rps4_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        5 => launchGroup4(rq.graph_group4_q8_g64_r5_rps2_bf16.single, 5, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r5_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        6 => launchGroup4(rq.graph_group4_q8_g64_r6_rps2_bf16.single, 6, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r6_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        7 => launchGroup4(rq.graph_group4_q8_g64_r7_rps2_bf16.single, 7, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r7_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
        else => launchGroup4(rq.graph_group4_q8_g64_r8_rps2_bf16.single, 8, 2, false, .{
            .fn_name_z = gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_fn,
            .msl_source = gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_msl,
            .math_mode = gen.nax_bf16_row_exact_group4_q8_g64_r8_rps2_bf16_metal_math_mode,
        }, dev, cache, enc, v, spec),
    };
}

/// Encodes unspecialized runtime-Params 4-matrix Q8-G64 projection (`1..16` rows, `K % 256 == 0`).
pub fn encodeGroup4Q8G64(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Group4Spec,
) DispatchError!DispatchResult {
    return encodeGroup4Q8G64Impl(false, dev, cache, enc, spec);
}

/// Fail-closed request-path dispatch for Group4 Q8-G64: at `M == 1` requires the prewarmed
/// `(k_dim, n0..n3)`-specialized `r1_rps4` / `r1_rps2` pipeline selected by `q8Group4M1Rps`
/// (`Error.PipelineNotPrepared` if missing; never falls back); at `M >= 2` uses runtime-kept
/// `r2_rps4`/`r4_rps4`/`r5..r8_rps2` per M5 Ultra proof.
pub fn encodeGroup4Q8G64Fc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: Group4Spec,
) DispatchError!DispatchResult {
    return encodeGroup4Q8G64Impl(true, dev, cache, enc, spec);
}

fn makeFakeFacts(shape: []const usize, dtype: op_contract.DType, buf_id: usize, byte_offset: usize) op_contract.ArgFacts {
    var sh: [op_contract.MAX_DIMS]i32 = @splat(0);
    var st: [op_contract.MAX_DIMS]i64 = @splat(0);
    var stride: i64 = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        sh[i] = @intCast(shape[i]);
        st[i] = stride;
        stride *= @as(i64, @intCast(shape[i]));
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(shape.len),
        .shape = sh,
        .strides = st,
        .buffer_id = buf_id,
        .byte_offset = byte_offset,
    };
}

test "row_exact_qmv: kernel rows of every family for 1 to 16 rows, and the Q8 list that a model prepares" {
    const q8_many = [16]u32{ 1, 2, 4, 4, 5, 6, 7, 4, 5, 5, 6, 6, 7, 7, 8, 4 };
    const q8_few = [16]u32{ 1, 2, 4, 4, 5, 6, 7, 4, 4, 4, 4, 4, 4, 4, 4, 4 };
    const want = [_]struct { RowFamily, [16]u32 }{
        .{ .{ .q8_single = 12352 }, q8_many }, // joined GDN input: timed as one matrix only at 1 row
        .{ .{ .q8_single = 9856 }, q8_many }, // joined attention input: timed as one matrix only at 1 row
        .{ .{ .q8_single = 8192 }, q8_many }, // PLE key
        .{ .{ .q8_single = 2048 }, q8_many }, // output projection, PLE value, drafter input
        .{ .{ .q8_single = 2047 }, q8_few },
        .{ .{ .q8_single = 512 }, q8_few }, // drafter k and v
        .{ .{ .q8_single = 128 }, q8_few }, // drafter index key
        .{ .q8_group4, .{ 1, 2, 4, 4, 5, 6, 7, 4, 5, 5, 6, 6, 7, 7, 4, 4 } },
        .{ .q6_single, .{ 1, 2, 3, 4, 5, 6, 7, 8, 5, 5, 6, 6, 7, 7, 8, 8 } },
        .{ .bf16, .{ 1, 2, 4, 4, 5, 6, 4, 4, 5, 5, 6, 6, 4, 4, 4, 4 } },
    };
    for (want) |w| {
        const family, const rows_for_m = w;
        for (rows_for_m, 1..) |rows, m| {
            try std.testing.expectEqual(rows, kernelRowsForM(family, @intCast(m)));
            if (family != .q8_single) continue;
            for (Q8G64_KERNEL_ROWS) |prepared| {
                if (kernelRowsForM(family, prepared) == rows) break;
            } else return error.KernelNotPrepared;
        }
    }
    // `prewarmQ8G64Fc` takes a served row count, so 8 would prepare the kernel of 4 rows; 15 runs the one of 8.
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 5, 6, 7, 15 }, &Q8G64_KERNEL_ROWS);
}

test "row_exact_qmv: fail-closed byte_offset alignment validation" {
    const M: usize = 4;
    const N: usize = 13;
    const K: usize = 256;

    // 1. Single Q8-G64: x_in % 16, w_q % 8, scales/biases % 2, y_out % 8
    {
        const ok: op_contract.Facts(SingleArg) = .init(.{
            .x_in = makeFakeFacts(&.{ M, K }, .bfloat16, 1, 16),
            .w_q = makeFakeFacts(&.{ N, K / 4 }, .uint32, 2, 8),
            .scales = makeFakeFacts(&.{ N, K / 64 }, .bfloat16, 3, 2),
            .biases = makeFakeFacts(&.{ N, K / 64 }, .bfloat16, 4, 2),
            .y_out = makeFakeFacts(&.{ M, N }, .bfloat16, 5, 8),
        });
        const v = try op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &ok, {});
        try std.testing.expectEqual(@as(u32, M), v.dims.m);
        try std.testing.expectEqual(@as(u32, N), v.dims.n);

        for ([_]usize{ 2, 4, 8 }) |bad_x| {
            var f = ok;
            f.getPtr(.x_in).*.?.byte_offset = bad_x;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &f, {}));
        }
        for ([_]usize{ 2, 4 }) |bad_w| {
            var f = ok;
            f.getPtr(.w_q).*.?.byte_offset = bad_w;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &f, {}));
        }
        {
            var f = ok;
            f.getPtr(.scales).*.?.byte_offset = 1;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &f, {}));
        }
        {
            var f = ok;
            f.getPtr(.biases).*.?.byte_offset = 1;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &f, {}));
        }
        for ([_]usize{ 2, 4 }) |bad_y| {
            var f = ok;
            f.getPtr(.y_out).*.?.byte_offset = bad_y;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &f, {}));
        }
    }

    // 2. Single Q6-G64: x_in % 16, w_q % 4 (`.uint32` element alignment), scales/biases % 2, y_out % 8 (BF16) / % 16 (F32)
    {
        const ok_bf16: op_contract.Facts(SingleArg) = .init(.{
            .x_in = makeFakeFacts(&.{ M, K }, .bfloat16, 1, 32),
            .w_q = makeFakeFacts(&.{ N, (K * 6) / 32 }, .uint32, 2, 4),
            .scales = makeFakeFacts(&.{ N, K / 64 }, .bfloat16, 3, 2),
            .biases = makeFakeFacts(&.{ N, K / 64 }, .bfloat16, 4, 2),
            .y_out = makeFakeFacts(&.{ M, N }, .bfloat16, 5, 8),
        });
        _ = try op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &ok_bf16, {});

        var bad_x = ok_bf16;
        bad_x.getPtr(.x_in).*.?.byte_offset = 8;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &bad_x, {}));

        for ([_]usize{ 1, 2 }) |bad_w_off| {
            var bad_w = ok_bf16;
            bad_w.getPtr(.w_q).*.?.byte_offset = bad_w_off;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &bad_w, {}));
        }

        var bad_y_bf16 = ok_bf16;
        bad_y_bf16.getPtr(.y_out).*.?.byte_offset = 4;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &bad_y_bf16, {}));

        var ok_f32 = ok_bf16;
        ok_f32.set(.y_out, makeFakeFacts(&.{ M, N }, .float32, 5, 16));
        const vf = try op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &ok_f32, {});
        try std.testing.expect(vf.dims.f32_out);

        for ([_]usize{ 4, 8, 12 }) |bad_y_f32| {
            var f = ok_f32;
            f.getPtr(.y_out).*.?.byte_offset = bad_y_f32;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q6_CONTRACT, .metal, &f, {}));
        }
    }

    // 3. Group4 Q8-G64: x_in % 16, w0..3 % 8, s0..3/b0..3 % 2, y0..3 % 8
    {
        const ok: op_contract.Facts(Group4Arg) = .init(.{
            .x_in = makeFakeFacts(&.{ M, K }, .bfloat16, 1, 16),
            .w0 = makeFakeFacts(&.{ 5, K / 4 }, .uint32, 2, 8),
            .s0 = makeFakeFacts(&.{ 5, K / 64 }, .bfloat16, 3, 2),
            .b0 = makeFakeFacts(&.{ 5, K / 64 }, .bfloat16, 4, 2),
            .w1 = makeFakeFacts(&.{ 6, K / 4 }, .uint32, 5, 16),
            .s1 = makeFakeFacts(&.{ 6, K / 64 }, .bfloat16, 6, 4),
            .b1 = makeFakeFacts(&.{ 6, K / 64 }, .bfloat16, 7, 4),
            .w2 = makeFakeFacts(&.{ 7, K / 4 }, .uint32, 8, 24),
            .s2 = makeFakeFacts(&.{ 7, K / 64 }, .bfloat16, 9, 6),
            .b2 = makeFakeFacts(&.{ 7, K / 64 }, .bfloat16, 10, 6),
            .w3 = makeFakeFacts(&.{ 15, K / 4 }, .uint32, 11, 32),
            .s3 = makeFakeFacts(&.{ 15, K / 64 }, .bfloat16, 12, 8),
            .b3 = makeFakeFacts(&.{ 15, K / 64 }, .bfloat16, 13, 8),
            .y0 = makeFakeFacts(&.{ M, 5 }, .bfloat16, 14, 8),
            .y1 = makeFakeFacts(&.{ M, 6 }, .bfloat16, 15, 16),
            .y2 = makeFakeFacts(&.{ M, 7 }, .bfloat16, 16, 24),
            .y3 = makeFakeFacts(&.{ M, 15 }, .bfloat16, 17, 32),
        });
        _ = try op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &ok, {});

        var bad_x = ok;
        bad_x.getPtr(.x_in).*.?.byte_offset = 8;
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &bad_x, {}));

        inline for (.{ Group4Arg.w0, Group4Arg.w1, Group4Arg.w2, Group4Arg.w3 }) |wa| {
            var f = ok;
            f.getPtr(wa).*.?.byte_offset = 4;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &f, {}));
        }
        inline for (.{ Group4Arg.s0, Group4Arg.b1, Group4Arg.s2, Group4Arg.b3 }) |sba| {
            var f = ok;
            f.getPtr(sba).*.?.byte_offset = 1;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &f, {}));
        }
        inline for (.{ Group4Arg.y0, Group4Arg.y1, Group4Arg.y2, Group4Arg.y3 }) |ya| {
            var f = ok;
            f.getPtr(ya).*.?.byte_offset = 4;
            try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &f, {}));
        }
    }
}

test "row_exact_qmv: single-owner M=1 Q8-G64 RPS selector pins served vs unserved shapes" {
    try std.testing.expectEqual(@as(u32, 4), q8SingleM1Rps(12352, 2048));
    try std.testing.expectEqual(@as(u32, 4), q8SingleM1Rps(9856, 2048));
    // Output projections (2048x4096: +6.6%..+8.5% on M5 Ultra) and unmeasured shapes stay on r1_rps1.
    try std.testing.expectEqual(@as(u32, 1), q8SingleM1Rps(2048, 4096));
    try std.testing.expectEqual(@as(u32, 1), q8SingleM1Rps(10240, 2048));
    try std.testing.expectEqual(@as(u32, 1), q8SingleM1Rps(2048, 2048));
    try std.testing.expectEqual(@as(u32, 1), q8SingleM1Rps(4096, 2048));
    try std.testing.expectEqual(@as(u32, 1), q8SingleM1Rps(13, 256));

    try std.testing.expectEqual(@as(u32, 4), q8Group4M1Rps(2048, 8192, 4096, 32, 32));
    try std.testing.expectEqual(@as(u32, 4), q8Group4M1Rps(2048, 8192, 512, 512, 640));
    // Unmeasured Group4 shapes stay on r1_rps2.
    try std.testing.expectEqual(@as(u32, 2), q8Group4M1Rps(2048, 512, 256, 64, 32));
    try std.testing.expectEqual(@as(u32, 2), q8Group4M1Rps(4096, 8192, 4096, 32, 32));
}

test "row_exact_qmv: exported MAX_ROWS / SINGLE_MAX_ROWS / GROUP4_MAX_ROWS / GROUP4_FC_MAX_ROWS match op_contract" {
    try std.testing.expectEqual(@as(u32, 16), MAX_ROWS);
    try std.testing.expectEqual(MAX_ROWS, SINGLE_MAX_ROWS);
    try std.testing.expectEqual(MAX_ROWS, GROUP4_MAX_ROWS);
    try std.testing.expectEqual(@as(u32, 1), GROUP4_FC_MAX_ROWS);

    const K: i32 = 256;
    const N: i32 = 16;
    const max_i: i32 = @intCast(MAX_ROWS);
    const over_i: i32 = @intCast(MAX_ROWS + 1);

    // Single Q8-G64 accepts MAX_ROWS and refuses MAX_ROWS + 1.
    const s_ok: op_contract.Facts(SingleArg) = .init(.{
        .x_in = makeFakeFacts(&.{ max_i, K }, .bfloat16, 1, 16),
        .w_q = makeFakeFacts(&.{ N, K / 4 }, .uint32, 2, 8),
        .scales = makeFakeFacts(&.{ N, K / 64 }, .bfloat16, 3, 2),
        .biases = makeFakeFacts(&.{ N, K / 64 }, .bfloat16, 4, 2),
        .y_out = makeFakeFacts(&.{ max_i, N }, .bfloat16, 5, 8),
    });
    _ = try op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &s_ok, {});

    var s_over = s_ok;
    s_over.set(.x_in, makeFakeFacts(&.{ over_i, K }, .bfloat16, 1, 16));
    s_over.set(.y_out, makeFakeFacts(&.{ over_i, N }, .bfloat16, 5, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&SINGLE_Q8_CONTRACT, .metal, &s_over, {}));

    // Group4 Q8-G64 accepts GROUP4_MAX_ROWS and refuses GROUP4_MAX_ROWS + 1.
    const g_ok: op_contract.Facts(Group4Arg) = .init(.{
        .x_in = makeFakeFacts(&.{ max_i, K }, .bfloat16, 1, 16),
        .w0 = makeFakeFacts(&.{ 8, K / 4 }, .uint32, 2, 8),
        .s0 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 3, 2),
        .b0 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 4, 2),
        .w1 = makeFakeFacts(&.{ 8, K / 4 }, .uint32, 5, 8),
        .s1 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 6, 2),
        .b1 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 7, 2),
        .w2 = makeFakeFacts(&.{ 8, K / 4 }, .uint32, 8, 8),
        .s2 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 9, 2),
        .b2 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 10, 2),
        .w3 = makeFakeFacts(&.{ 8, K / 4 }, .uint32, 11, 8),
        .s3 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 12, 2),
        .b3 = makeFakeFacts(&.{ 8, K / 64 }, .bfloat16, 13, 2),
        .y0 = makeFakeFacts(&.{ max_i, 8 }, .bfloat16, 14, 8),
        .y1 = makeFakeFacts(&.{ max_i, 8 }, .bfloat16, 15, 8),
        .y2 = makeFakeFacts(&.{ max_i, 8 }, .bfloat16, 16, 8),
        .y3 = makeFakeFacts(&.{ max_i, 8 }, .bfloat16, 17, 8),
    });
    _ = try op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &g_ok, {});

    var g_over = g_ok;
    g_over.set(.x_in, makeFakeFacts(&.{ over_i, K }, .bfloat16, 1, 16));
    g_over.set(.y0, makeFakeFacts(&.{ over_i, 8 }, .bfloat16, 14, 8));
    g_over.set(.y1, makeFakeFacts(&.{ over_i, 8 }, .bfloat16, 15, 8));
    g_over.set(.y2, makeFakeFacts(&.{ over_i, 8 }, .bfloat16, 16, 8));
    g_over.set(.y3, makeFakeFacts(&.{ over_i, 8 }, .bfloat16, 17, 8));
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&GROUP4_Q8_CONTRACT, .metal, &g_over, {}));
}
