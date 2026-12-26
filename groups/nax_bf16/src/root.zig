// SPDX-License-Identifier: Apache-2.0
//! Composable Metal 4.0 MLX-affine quantized BF16 & MoE kernel group (`turbonax_nax_bf16`).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");

pub const graphs = @import("graphs.zig");
pub const oq4e_graphs = @import("oq4e_graphs.zig");
pub const moe_decode_graphs = @import("moe_decode_graphs.zig");
pub const moe_prefill_graphs = @import("moe_prefill_graphs.zig");
pub const bf16_moe_decode_graphs = @import("bf16_moe_decode_graphs.zig");
pub const bf16_moe_decode = @import("bf16_moe_decode.zig");
pub const affine_matmul = @import("affine_matmul.zig");
pub const affine_dequant = @import("affine_dequant.zig");
pub const embed_gather = @import("embed_gather.zig");
pub const dispatch = @import("dispatch.zig");
pub const moe_dispatch = @import("moe_dispatch.zig");
pub const moe_decode = @import("moe_decode_dispatch.zig");
pub const moe_prefill_dispatch = @import("moe_prefill_dispatch.zig");
pub const q4_row_inv = @import("q4_row_inv_dispatch.zig");
pub const prewarmQ4RowInvFc = q4_row_inv.prewarmQ4RowInvFc;
pub const encodeQ4RowInvFc = q4_row_inv.encodeFc;
pub const sigtab_gates = @import("sigtab_gates_dispatch.zig");
pub const row_exact_qmv_graphs = @import("row_exact_qmv_graphs.zig");
pub const row_exact_qmv = @import("row_exact_qmv_dispatch.zig");
pub const prewarmQ8G64Fc = row_exact_qmv.prewarmQ8G64Fc;
pub const encodeQ8G64Fc = row_exact_qmv.encodeQ8G64Fc;
pub const prewarmGroup4Q8G64M1Fc = row_exact_qmv.prewarmGroup4Q8G64M1Fc;
pub const encodeGroup4Q8G64Fc = row_exact_qmv.encodeGroup4Q8G64Fc;
pub const row_exact_bf16_gemv_graphs = @import("row_exact_bf16_gemv_graphs.zig");
pub const row_exact_bf16_gemv = @import("row_exact_bf16_gemv_dispatch.zig");
pub const encodeRowExactBf16Gemv = row_exact_bf16_gemv.encodeRowExactBf16Gemv;

pub const AffineFormat = graphs.AffineFormat;

pub const NaxBf16GemmParams = oq4e_graphs.NaxBf16GemmParams;
pub const NaxBf16MoeParams = oq4e_graphs.NaxBf16MoeParams;
pub const Q4RowInvParams = oq4e_graphs.Q4RowInvParams;
pub const SigtabGateMulParams = oq4e_graphs.SigtabGateMulParams;
pub const SigtabStridedGateMulParams = oq4e_graphs.SigtabStridedGateMulParams;
pub const SigtabSwigluParams = oq4e_graphs.SigtabSwigluParams;
pub const SigtabSwigluJoinedParams = oq4e_graphs.SigtabSwigluJoinedParams;

pub const LaunchGeometry = struct {
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub fn launchGeometry(tile: fusion.contract.MatmulTileConfig, m: u32, n: u32) LaunchGeometry {
    const tm = ceilDiv(m, @as(u32, tile.bm));
    const tn = ceilDiv(n, @as(u32, tile.bn));
    const tg_x: u32 = @as(u32, tile.nsg) * 32;
    if (tile.swz > 0) {
        return .{
            .grid_x = tm * tn * @as(u32, tile.split_k),
            .grid_y = 1,
            .grid_z = 1,
            .tg_x = tg_x,
            .tg_y = 1,
            .tg_z = 1,
        };
    }
    return .{
        .grid_x = tn,
        .grid_y = tm,
        .grid_z = @as(u32, tile.split_k),
        .tg_x = tg_x,
        .tg_y = 1,
        .tg_z = 1,
    };
}

const OQ4E_BUNDLES = [_]qs.KernelBundle{
    .{ .fn_name_z = gen.nax_bf16_gemm_nt_bf16_metal_fn, .msl_source = gen.nax_bf16_gemm_nt_bf16_metal_msl, .math_mode = gen.nax_bf16_gemm_nt_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_gemm_q4_g64_bf16_metal_fn, .msl_source = gen.nax_bf16_gemm_q4_g64_bf16_metal_msl, .math_mode = gen.nax_bf16_gemm_q4_g64_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_narrow_nt_bf16_metal_fn, .msl_source = gen.nax_bf16_narrow_nt_bf16_metal_msl, .math_mode = gen.nax_bf16_narrow_nt_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_nt_bf16_metal_fn, .msl_source = gen.nax_bf16_moe_nt_bf16_metal_msl, .math_mode = gen.nax_bf16_moe_nt_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_nt_scatter_det_i32_metal_fn, .msl_source = gen.nax_bf16_moe_nt_scatter_det_i32_metal_msl, .math_mode = gen.nax_bf16_moe_nt_scatter_det_i32_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_q4_g64_bf16_metal_fn, .msl_source = gen.nax_bf16_moe_q4_g64_bf16_metal_msl, .math_mode = gen.nax_bf16_moe_q4_g64_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_fn, .msl_source = gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_msl, .math_mode = gen.nax_bf16_moe_q4_g64_scatter_det_i32_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_q4_g64_row_inv_bf16_metal_fn, .msl_source = gen.nax_bf16_q4_g64_row_inv_bf16_metal_msl, .math_mode = gen.nax_bf16_q4_g64_row_inv_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_q4_g64_row_inv_f16_metal_fn, .msl_source = gen.nax_bf16_q4_g64_row_inv_f16_metal_msl, .math_mode = gen.nax_bf16_q4_g64_row_inv_f16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_q4_g64_row_inv_f32_metal_fn, .msl_source = gen.nax_bf16_q4_g64_row_inv_f32_metal_msl, .math_mode = gen.nax_bf16_q4_g64_row_inv_f32_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_fn, .msl_source = gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_msl, .math_mode = gen.nax_bf16_sigtab_sigmoid_gate_mul_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_fn, .msl_source = gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_msl, .math_mode = gen.nax_bf16_sigtab_strided_sigmoid_gate_mul_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_sigtab_swiglu_bf16_metal_fn, .msl_source = gen.nax_bf16_sigtab_swiglu_bf16_metal_msl, .math_mode = gen.nax_bf16_sigtab_swiglu_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_fn, .msl_source = gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_msl, .math_mode = gen.nax_bf16_sigtab_swiglu_joined_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_prefill_route_hist_metal_fn, .msl_source = gen.nax_bf16_moe_prefill_route_hist_metal_msl, .math_mode = gen.nax_bf16_moe_prefill_route_hist_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_prefill_route_scan_tiles_metal_fn, .msl_source = gen.nax_bf16_moe_prefill_route_scan_tiles_metal_msl, .math_mode = gen.nax_bf16_moe_prefill_route_scan_tiles_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_prefill_route_scatter_metal_fn, .msl_source = gen.nax_bf16_moe_prefill_route_scatter_metal_msl, .math_mode = gen.nax_bf16_moe_prefill_route_scatter_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_fn, .msl_source = gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_msl, .math_mode = gen.nax_bf16_moe_compact_q4_g64_gateup_swiglu_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_compact_q4_g64_down_metal_fn, .msl_source = gen.nax_bf16_moe_compact_q4_g64_down_metal_msl, .math_mode = gen.nax_bf16_moe_compact_q4_g64_down_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_fn, .msl_source = gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_msl, .math_mode = gen.nax_bf16_moe_gather_reduce_plain_bf16_metal_math_mode },
    .{ .fn_name_z = gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_fn, .msl_source = gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_msl, .math_mode = gen.nax_bf16_moe_gather_reduce_shared_bf16_metal_math_mode },
};

/// Complete list of AOT-precompiled bundles in `turbonax_nax_bf16` (zero runtime JIT).
pub fn allServedBundles() []const qs.KernelBundle {
    const S = struct {
        const mm = affine_matmul.allServedBundles();
        const dq = affine_dequant.allServedBundles();
        const emb = embed_gather.allServedBundles();
        const md = moe_decode.allServedBundles();
        const rq = row_exact_qmv.allServedBundles();
        const rb = row_exact_bf16_gemv.allServedBundles();
        const combined = blk: {
            var arr: [mm.len + dq.len + emb.len + md.len + OQ4E_BUNDLES.len + rq.len + rb.len]qs.KernelBundle = undefined;
            @memcpy(arr[0..mm.len], mm);
            @memcpy(arr[mm.len .. mm.len + dq.len], dq);
            @memcpy(arr[mm.len + dq.len .. mm.len + dq.len + emb.len], emb);
            @memcpy(arr[mm.len + dq.len + emb.len .. mm.len + dq.len + emb.len + md.len], md);
            @memcpy(arr[mm.len + dq.len + emb.len + md.len .. mm.len + dq.len + emb.len + md.len + OQ4E_BUNDLES.len], &OQ4E_BUNDLES);
            @memcpy(arr[mm.len + dq.len + emb.len + md.len + OQ4E_BUNDLES.len .. mm.len + dq.len + emb.len + md.len + OQ4E_BUNDLES.len + rq.len], rq);
            @memcpy(arr[mm.len + dq.len + emb.len + md.len + OQ4E_BUNDLES.len + rq.len ..], rb);
            break :blk arr;
        };
    };
    return &S.combined;
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(graphs);
    std.testing.refAllDecls(moe_decode_graphs);
    std.testing.refAllDecls(affine_matmul);
    std.testing.refAllDecls(affine_dequant);
    std.testing.refAllDecls(embed_gather);
    std.testing.refAllDecls(dispatch);
    std.testing.refAllDecls(moe_dispatch);
    std.testing.refAllDecls(moe_decode);
    std.testing.refAllDecls(moe_prefill_graphs);
    std.testing.refAllDecls(moe_prefill_dispatch);
    std.testing.refAllDecls(q4_row_inv);
    std.testing.refAllDecls(sigtab_gates);
    std.testing.refAllDecls(row_exact_qmv_graphs);
    std.testing.refAllDecls(row_exact_qmv);
    std.testing.refAllDecls(row_exact_bf16_gemv_graphs);
    std.testing.refAllDecls(row_exact_bf16_gemv);
    std.testing.refAllDecls(bf16_moe_decode_graphs);
    std.testing.refAllDecls(bf16_moe_decode);
}
