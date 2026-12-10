//! Fused HINT8 3D MoE kernels (`I8-H256-B256F`):
//!   - `coopGemmStage1SwigluQuantB256`: prefill BM=64 x block_inter=256 NAX Stage-1 + SwiGLU + H256 + F quant
//!   - `swigluQuantHint8`: standalone fused SwiGLU + splitmix64 + FWHT + F quantizer for any `inter`
//!   - `coopGemmStage2ScatterB256`: prefill BM=64 x BN=128 NAX Stage-2 + weighted atomic scatter-reduce -> `[M, K]`
//!   - `moeGemvStage1SwigluRot`: decode M=1..8 Stage-1 + SwiGLU + splitmix64 + H256 FWHT -> `act_rot [M*topk, inter]`
//!   - `moeGemvStage2WeightedSum`: decode M=1..8 Stage-2 across `topk` experts + weighted sum -> `[M, K]`

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const hint8_gemv = @import("hint8_gemv.zig");
const hint8_moe = @import("hint8_moe.zig");
const SIGN_LUT_HEADER = @import("sign_lut.zig").SIGN_LUT_HEADER;

pub const FUSED_SRC = @embedFile("hint8_moe_fused.metal");
pub const MPP_HEADER = @embedFile("../mpp.metal");

pub const QuantI8 = struct {
    q: mlx.mlx_array,
    s: mlx.mlx_array,

    pub fn deinit(qa: *QuantI8) void {
        _ = mlx.mlx_array_free(qa.q);
        _ = mlx.mlx_array_free(qa.s);
    }
};

var g_fused_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
const SwigluRotCfgKey = struct { total_pairs: c_int, inter: c_int, in_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1H8SharedCfgKey = struct { m_rows: c_int, k_dim: c_int, inter: c_int, topk: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1H8V24CfgKey = struct { m_rows: c_int, k_dim: c_int, n_out: c_int, topk: c_int, nsg: c_int, rows_sg: c_int, with_shared: bool, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1DedupH8CfgKey = struct { m_rows: c_int, k_dim: c_int, n_out: c_int, topk: c_int, nsg: c_int, rows_sg: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H8CfgKey = struct { m_rows: c_int, k_dim: c_int, inter: c_int, topk: c_int, with_shared: bool, act_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2DedupH8CfgKey = struct { m_rows: c_int, k_dim: c_int, inter: c_int, topk: c_int, nsg: c_int, with_shared: bool, act_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H8InlineSharedCfgKey = struct { m_rows: c_int, k_dim: c_int, inter: c_int, topk: c_int, act_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GroupSmallMCfgKey = struct { total_pairs: c_int, e_cnt: c_int, max_u: c_int };
const GroupedH8CfgKey = struct { total_pairs: c_int, n_out: c_int, k_dim: c_int, topk: c_int, is_stage1: bool, apply_score: bool, max_u: c_int, x_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const SumTopKCfgKey = struct { m_rows: c_int, k_out: c_int, topk: c_int, out_dt: mlx.mlx_dtype };
const SumTopKSharedCfgKey = struct { m_rows: c_int, k_out: c_int, topk: c_int, in_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, gt_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const AddSharedCfgKey = struct { m_rows: c_int, k_dim: c_int, rt_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int };
const SwigluQuantCfgKey = struct { total_pairs: c_int, inter: c_int, h: c_int, b_blk: c_int, invb_bits: u32, in_dt: mlx.mlx_dtype, swq_4row: bool, swq_fast: bool, swq_rps: c_int };
const GemvI8H8CfgKey = struct { total_pairs: c_int, n_out: c_int, k_dim: c_int, topk: c_int, is_stage1: bool, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2I8H8CfgKey = struct { m_rows: c_int, k_dim: c_int, inter: c_int, topk: c_int, with_shared: bool, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RotRouterGateCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, rot_dt: mlx.mlx_dtype };
const Stage1SharedMCfgKey = struct { m_rows: c_int, k_dim: c_int, n_out: c_int, topk: c_int, nsg: c_int, rows_sg: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RouterTopKGateCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, nsg: c_int, in_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1CoopH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, is_mapped: bool };
const Stage2ScatterH8CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype, bm_t: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, ot_f16: bool, tile_x: bool, expert_persist: bool, coalesce_tiles: bool, tile_pair: c_int, grid_exp: c_int, direct_scatter: bool, n_rep: c_int };
const Stage2SlotScatterCfgKey = struct { base: Stage2ScatterH8CfgKey, n_off: c_int, n_strip: c_int, slot_dt: mlx.mlx_dtype };
const SlotReduceCfgKey = struct { m_rows: c_int, k_strip: c_int, k_full: c_int, n_off: c_int, topk: c_int, slot_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int, tg_x: c_int, tg_y: c_int, with_shared: bool };
const DetI32FinCfgKey = struct { m_rows: c_int, k_out: c_int, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int, tg_x: c_int, tg_y: c_int, det_mode: u8, with_shared: bool };
const Stage2DetI32CfgKey = struct { base: Stage2ScatterH8CfgKey, det_mode: u8 };
const Stage2FastH8CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype, bm_t: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, tile_x: bool, sc_smem: bool, det_i32_mode: u8 };
const GatherXCfgKey = struct { total_pairs: c_int, k_dim: c_int, m_rows: c_int };
const Stage1PreH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_sub: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, sgb: c_int, tile_x: bool, expert_persist: bool, tile_pair: c_int, grid_exp: c_int, half_reg: bool };
const Stage1FastH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_sub: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, sgb: c_int, tile_x: bool, half_reg: bool };
const Stage1ResH8CfgKey = struct { total_pairs: c_int, max_chunks: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, sgb: c_int, batch_t: c_int, tile_x: bool, half_reg: bool };
const ResChunksCfgKey = struct { out_max_chunks: c_int, res_tiles: c_int };
const PairTilesCfgKey = struct { out_max_tiles: c_int };
const Stage1SplitSwigluCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, t_batch: c_int, tile_x: bool, expert_persist: bool, coalesce_tiles: bool, p_overlap: bool, fast_silu: bool, grid_exp: c_int, out_dt: mlx.mlx_dtype };
const Stage1SplitSwigluDirectCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, tile_x: bool, fast_silu: bool, pipe_t: c_int, out_dt: mlx.mlx_dtype };
const Stage1DirectFusedCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, nsg_t: c_int, tile_x: bool, fast_silu: bool, pipe_mode: bool };
const RotQuant256CfgKey = struct { total_pairs: c_int, inter: c_int, in_dt: mlx.mlx_dtype, rq_fast: bool };
const Stage2SortedH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, out_dt: mlx.mlx_dtype, bm_t: c_int, bn_t: c_int, nsg_t: c_int, tile_x: bool };
const InvOrdCfgKey = struct { total_pairs: c_int, ord_dt: mlx.mlx_dtype };
const ScatterRedH8CfgKey = struct { m_rows: c_int, k_dim: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, tg_t: c_int, vec_w: c_int, with_shared: bool };
const DenseStage1SwigluCfgKey = struct { m_rows: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, sgb_t: c_int };
const DenseStage1FastCfgKey = struct { m_rows: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, sgb_t: c_int, dual_t: c_int, swz_t: c_int, ot_rows_t: c_int };
const RouterTopKGatePrefillCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, bm_t: c_int, nsg_t: c_int, dyn_t: c_int, in_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RouterTopKGatePrefillI8CfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, bm_t: c_int, nsg_t: c_int, out_dt: mlx.mlx_dtype };
var g_swiglu_rot_cfgs: std.AutoHashMapUnmanaged(SwigluRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_h8_shared_cfgs: std.AutoHashMapUnmanaged(Stage1H8SharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_h8_v24_cfgs: std.AutoHashMapUnmanaged(Stage1H8V24CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_dedup_h8_cfgs: std.AutoHashMapUnmanaged(Stage1DedupH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h8_cfgs: std.AutoHashMapUnmanaged(Stage2H8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_dedup_h8_cfgs: std.AutoHashMapUnmanaged(Stage2DedupH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h8_inline_shared_cfgs: std.AutoHashMapUnmanaged(Stage2H8InlineSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_group_sm_cfgs: std.AutoHashMapUnmanaged(GroupSmallMCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h8_cfgs: std.AutoHashMapUnmanaged(GroupedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_sum_topk_cfgs: std.AutoHashMapUnmanaged(SumTopKCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_v2_h8_cfgs: std.AutoHashMapUnmanaged(GroupedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_sum_topk_shared_cfgs: std.AutoHashMapUnmanaged(SumTopKSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_add_shared_cfgs: std.AutoHashMapUnmanaged(AddSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_swq_h8_cfgs: std.AutoHashMapUnmanaged(SwigluQuantCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_i8_h8_cfgs: std.AutoHashMapUnmanaged(GemvI8H8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_i8_h8_cfgs: std.AutoHashMapUnmanaged(Stage2I8H8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_router_gate_cfgs: std.AutoHashMapUnmanaged(RotRouterGateCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_router_gate_shared_m_cfgs: std.AutoHashMapUnmanaged(RotRouterGateCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_shared_m_cfgs: std.AutoHashMapUnmanaged(Stage1SharedMCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_cfgs: std.AutoHashMapUnmanaged(RouterTopKGateCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_coop_h8_cfgs: std.AutoHashMapUnmanaged(Stage1CoopH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_scatter_h8_cfgs: std.AutoHashMapUnmanaged(Stage2ScatterH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_slot_scatter_cfgs: std.AutoHashMapUnmanaged(Stage2SlotScatterCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_slot_reduce_cfgs: std.AutoHashMapUnmanaged(SlotReduceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_det_i32_cfgs: std.AutoHashMapUnmanaged(Stage2DetI32CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_det_i32_fin_cfgs: std.AutoHashMapUnmanaged(DetI32FinCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_fast_h8_cfgs: std.AutoHashMapUnmanaged(Stage2FastH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gather_x_cfgs: std.AutoHashMapUnmanaged(GatherXCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_pre_h8_cfgs: std.AutoHashMapUnmanaged(Stage1PreH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_fast_h8_cfgs: std.AutoHashMapUnmanaged(Stage1FastH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_res_h8_cfgs: std.AutoHashMapUnmanaged(Stage1ResH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_res_chunks_cfgs: std.AutoHashMapUnmanaged(ResChunksCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_pair_tiles_cfgs: std.AutoHashMapUnmanaged(PairTilesCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_split_sw_cfgs: std.AutoHashMapUnmanaged(Stage1SplitSwigluCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_split_sw_direct_cfgs: std.AutoHashMapUnmanaged(Stage1SplitSwigluDirectCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_direct_fused_cfgs: std.AutoHashMapUnmanaged(Stage1DirectFusedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_quant256_cfgs: std.AutoHashMapUnmanaged(RotQuant256CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_sorted_h8_cfgs: std.AutoHashMapUnmanaged(Stage2SortedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_inv_ord_cfgs: std.AutoHashMapUnmanaged(InvOrdCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_scatter_red_h8_cfgs: std.AutoHashMapUnmanaged(ScatterRedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dense_stage1_cfgs: std.AutoHashMapUnmanaged(DenseStage1SwigluCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dense_stage1_fast_cfgs: std.AutoHashMapUnmanaged(DenseStage1FastCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_prefill_cfgs: std.AutoHashMapUnmanaged(RouterTopKGatePrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_prefill_i8_cfgs: std.AutoHashMapUnmanaged(RouterTopKGatePrefillI8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var stage1_coop_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_slot_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;
var slot_reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var slot_reduce_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_single_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_dual_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_dual_rc_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_sparse_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_det5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_det5_rc_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_build_table_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_build_table_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var det_i32_fin_single_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_single_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_dual_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_dual_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_sparse_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_sparse_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_det5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det_i32_fin_det5_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_fast_det_i32_single_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_fast_det_i32_dual_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_fast_det_i32_sparse_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_fast_det_i32_det5_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gather_x_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_pre_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_res_kernel: ?mlx.mlx_fast_metal_kernel = null;
var res_chunks_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_split_sw_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_split_sw_direct_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_direct_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_direct_fused_pipe_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_quant256_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_quant256_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_sorted_kernel: ?mlx.mlx_fast_metal_kernel = null;
var inv_ord_kernel: ?mlx.mlx_fast_metal_kernel = null;
var scatter_red_kernel: ?mlx.mlx_fast_metal_kernel = null;
var scatter_red_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_gemv_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_gemv_v24_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_gemv_v24_routed_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_dedup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_dedup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_dedup_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_inline_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_rot_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_tiles_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_hist_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;
var group_small_m_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_gemv_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var add_shared_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_gemv_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_i8_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_router_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_router_gate_shared_m_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_shared_m_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_prefill_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dense_stage1_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dense_stage1_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var pair_tiles_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [*:0]const u8,
    atomic_out: bool,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, in_vec, out_vec, FUSED_SRC, hdr, true, atomic_out);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getStage1CoopKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_coop_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 1\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_swiglu_quant_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_coop_kernel = kern;
    return kern;
}

fn getStage2ScatterKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_scatter_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage2_scatter_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        hdr,
        true,
    );
    stage2_scatter_kernel = kern;
    return kern;
}

fn getStage2SlotScatterKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_slot_scatter_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define SLOT_SCATTER 1\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage2_slot_scatter_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        hdr,
        false,
    );
    stage2_slot_scatter_kernel = kern;
    return kern;
}

fn getSlotReduceKernel(with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (with_shared) {
        if (slot_reduce_shared_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_slot_reduce_shared",
            &.{ "Y_SLOTS", "SHARED", "GATE" },
            &.{"Y"},
            "#define FUSED_MOE_MODE 44\n#define WITH_SHARED 1\n",
            false,
        );
        slot_reduce_shared_kernel = kern;
        return kern;
    }
    if (slot_reduce_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_slot_reduce",
        &.{"Y_SLOTS"},
        &.{"Y"},
        "#define FUSED_MOE_MODE 44\n#define WITH_SHARED 0\n",
        false,
    );
    slot_reduce_kernel = kern;
    return kern;
}

fn det5RowcheckEnabled() bool {
    if (std.c.getenv("TNX_MOE_S2_DET5_ROWCHECK")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return true;
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return false;
}

fn getStage2DetI32Kernel(det_mode: u8) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det_mode == 5) {
        if (det5RowcheckEnabled()) {
            if (stage2_det_i32_det5_rc_kernel) |kern| return kern;
            const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#define DET5_ROWCHECK 1\n#include <metal_atomic>\n" ++ MPP_HEADER;
            const kern = try buildKernel(
                "hint8_moe_coop_stage2_det_i32_det5_rc_b256",
                &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
                &.{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" },
                hdr,
                true,
            );
            stage2_det_i32_det5_rc_kernel = kern;
            return kern;
        }
        if (stage2_det_i32_det5_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#include <metal_atomic>\n" ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage2_det_i32_det5_b256",
            &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" },
            hdr,
            true,
        );
        stage2_det_i32_det5_kernel = kern;
        return kern;
    }
    if (det_mode == 4) {
        if (stage2_det_i32_sparse_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 4\n#include <metal_atomic>\n" ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage2_det_i32_sparse_b256",
            &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "HT_KEY", "HT_VAL", "OVF_MASK", "Y_OVF" },
            hdr,
            true,
        );
        stage2_det_i32_sparse_kernel = kern;
        return kern;
    }
    if (det_mode == 2) {
        if (det5RowcheckEnabled()) {
            if (stage2_det_i32_dual_rc_kernel) |kern| return kern;
            const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 2\n#define DET5_ROWCHECK 1\n#include <metal_atomic>\n" ++ MPP_HEADER;
            const kern = try buildKernel(
                "hint8_moe_coop_stage2_det_i32_dual_rc_b256",
                &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
                &.{ "Y", "Y_HI", "Y_OVF", "Y_ROW_OVF" },
                hdr,
                true,
            );
            stage2_det_i32_dual_rc_kernel = kern;
            return kern;
        }
        if (stage2_det_i32_dual_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage2_det_i32_dual_b256",
            &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "Y_HI", "Y_OVF", "Y_ROW_OVF" },
            hdr,
            true,
        );
        stage2_det_i32_dual_kernel = kern;
        return kern;
    }
    if (stage2_det_i32_single_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 1\n#include <metal_atomic>\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage2_det_i32_single_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        hdr,
        true,
    );
    stage2_det_i32_single_kernel = kern;
    return kern;
}

fn getDet5BuildTableKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det5_build_table_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 46\n#include <metal_atomic>\n";
    const kern = try buildKernel(
        "hint8_moe_det5_build_table",
        &.{ "OVF_IDX", "OVF_VAL", "OVF_CNT" },
        &.{ "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT" },
        hdr,
        true,
    );
    det5_build_table_kernel = kern;
    return kern;
}

fn getDetI32FinKernel(det_mode: u8, with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det_mode == 5) {
        if (with_shared) {
            if (det_i32_fin_det5_shared_kernel) |kern| return kern;
            const kern = try buildKernel(
                "hint8_moe_det_i32_fin_det5_shared",
                &.{ "Y_ACC", "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT", "SHARED", "GATE" },
                &.{"Y"},
                "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 5\n#define WITH_SHARED 1\n",
                false,
            );
            det_i32_fin_det5_shared_kernel = kern;
            return kern;
        }
        if (det_i32_fin_det5_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_det_i32_fin_det5",
            &.{ "Y_ACC", "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT" },
            &.{"Y"},
            "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 5\n#define WITH_SHARED 0\n",
            false,
        );
        det_i32_fin_det5_kernel = kern;
        return kern;
    }
    if (det_mode == 4) {
        if (with_shared) {
            if (det_i32_fin_sparse_shared_kernel) |kern| return kern;
            const kern = try buildKernel(
                "hint8_moe_det_i32_fin_sparse_shared",
                &.{ "Y_ACC", "HT_KEY", "HT_VAL", "OVF_MASK", "Y_OVF", "SHARED", "GATE" },
                &.{"Y"},
                "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 4\n#define WITH_SHARED 1\n",
                false,
            );
            det_i32_fin_sparse_shared_kernel = kern;
            return kern;
        }
        if (det_i32_fin_sparse_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_det_i32_fin_sparse",
            &.{ "Y_ACC", "HT_KEY", "HT_VAL", "OVF_MASK", "Y_OVF" },
            &.{"Y"},
            "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 4\n#define WITH_SHARED 0\n",
            false,
        );
        det_i32_fin_sparse_kernel = kern;
        return kern;
    }
    if (det_mode == 2) {
        if (with_shared) {
            if (det_i32_fin_dual_shared_kernel) |kern| return kern;
            const kern = try buildKernel(
                "hint8_moe_det_i32_fin_dual_shared",
                &.{ "Y_ACC", "Y_HI", "Y_OVF", "Y_ROW_OVF", "SHARED", "GATE" },
                &.{"Y"},
                "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 2\n#define WITH_SHARED 1\n",
                false,
            );
            det_i32_fin_dual_shared_kernel = kern;
            return kern;
        }
        if (det_i32_fin_dual_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_det_i32_fin_dual",
            &.{ "Y_ACC", "Y_HI", "Y_OVF", "Y_ROW_OVF" },
            &.{"Y"},
            "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 2\n#define WITH_SHARED 0\n",
            false,
        );
        det_i32_fin_dual_kernel = kern;
        return kern;
    }
    if (with_shared) {
        if (det_i32_fin_single_shared_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_det_i32_fin_single_shared",
            &.{ "Y_ACC", "SHARED", "GATE" },
            &.{"Y"},
            "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 1\n#define WITH_SHARED 1\n",
            false,
        );
        det_i32_fin_single_shared_kernel = kern;
        return kern;
    }
    if (det_i32_fin_single_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_det_i32_fin_single",
        &.{"Y_ACC"},
        &.{"Y"},
        "#define FUSED_MOE_MODE 45\n#define DET_I32_MODE 1\n#define WITH_SHARED 0\n",
        false,
    );
    det_i32_fin_single_kernel = kern;
    return kern;
}

fn getStage2FastKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_fast_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 29\n#include <metal_atomic>\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage2_fast_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        hdr,
        true,
    );
    stage2_fast_kernel = kern;
    return kern;
}

fn getStage2FastDetI32Kernel(det_mode: u8) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det_mode == 5) {
        if (stage2_fast_det_i32_det5_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 29\n#define DET_I32_MODE 5\n#include <metal_atomic>\n" ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage2_fast_det_i32_det5_b256",
            &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "OVF_IDX", "OVF_VAL", "OVF_CNT" },
            hdr,
            true,
        );
        stage2_fast_det_i32_det5_kernel = kern;
        return kern;
    }
    if (det_mode == 4) {
        if (stage2_fast_det_i32_sparse_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 29\n#define DET_I32_MODE 4\n#include <metal_atomic>\n" ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage2_fast_det_i32_sparse_b256",
            &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "HT_KEY", "HT_VAL", "OVF_MASK", "Y_OVF" },
            hdr,
            true,
        );
        stage2_fast_det_i32_sparse_kernel = kern;
        return kern;
    }
    if (det_mode == 2) {
        if (stage2_fast_det_i32_dual_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 29\n#define DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage2_fast_det_i32_dual_b256",
            &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
            &.{ "Y", "Y_HI", "Y_OVF", "Y_ROW_OVF" },
            hdr,
            true,
        );
        stage2_fast_det_i32_dual_kernel = kern;
        return kern;
    }
    if (stage2_fast_det_i32_single_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 29\n#define DET_I32_MODE 1\n#include <metal_atomic>\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage2_fast_det_i32_single_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        hdr,
        true,
    );
    stage2_fast_det_i32_single_kernel = kern;
    return kern;
}

fn getGatherXKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (gather_x_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 19\n";
    const kern = try buildKernel("hint8_moe_gather_x", &.{ "XQ", "XS", "RMAP" }, &.{ "XQ_S", "XS_S" }, hdr, false);
    gather_x_kernel = kern;
    return kern;
}

fn getStage1PreKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_pre_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 20\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_pre_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_pre_kernel = kern;
    return kern;
}

fn getStage1FastKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_fast_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 30\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_fast_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_fast_kernel = kern;
    return kern;
}

fn getStage1ResKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_res_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 31\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_res_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "CTILES", "CTCOUNT" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_res_kernel = kern;
    return kern;
}

fn getResChunksKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (res_chunks_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 32\n";
    const kern = try buildKernel("hint8_moe_res_chunks", &.{ "TILES", "TCOUNT" }, &.{ "CTILES", "CTCOUNT" }, hdr, false);
    res_chunks_kernel = kern;
    return kern;
}

fn getStage1SplitSwigluKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_split_sw_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 25\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_split_sw_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" },
        &.{"ACT_SW"},
        hdr,
        false,
    );
    stage1_split_sw_kernel = kern;
    return kern;
}

fn getStage1SplitSwigluDirectKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_split_sw_direct_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 36\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_split_sw_direct_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" },
        &.{"ACT_SW"},
        hdr,
        false,
    );
    stage1_split_sw_direct_kernel = kern;
    return kern;
}

fn getStage1DirectFusedKernel(pipe_mode: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (pipe_mode) {
        if (stage1_direct_fused_pipe_kernel) |kern| return kern;
        const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 37\n#define M37_PIPE 1\n" ++ SIGN_LUT_HEADER ++ MPP_HEADER;
        const kern = try buildKernel(
            "hint8_moe_coop_stage1_direct_fused_pipe_b256",
            &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" },
            &.{ "ACT_Q", "ACT_S" },
            hdr,
            false,
        );
        stage1_direct_fused_pipe_kernel = kern;
        return kern;
    }
    if (stage1_direct_fused_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 37\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_direct_fused_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_direct_fused_kernel = kern;
    return kern;
}

fn getRotQuant256Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_quant256_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\n";
    const kern = try buildKernel(
        "hint8_moe_rot_quant256",
        &.{"ACT_SW"},
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    rot_quant256_kernel = kern;
    return kern;
}

fn getRotQuant256FastKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_quant256_fast_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\n#define RQ_FAST 1\n";
    const kern = try buildKernel(
        "hint8_moe_rot_quant256_fast",
        &.{"ACT_SW"},
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    rot_quant256_fast_kernel = kern;
    return kern;
}

fn getStage2SortedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_sorted_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 21\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage2_sorted_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT" },
        &.{"Y_SORTED"},
        hdr,
        false,
    );
    stage2_sorted_kernel = kern;
    return kern;
}

fn getInvOrdKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (inv_ord_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 22\n";
    const kern = try buildKernel("hint8_moe_inv_ord", &.{"ORDER"}, &.{"INV_ORD"}, hdr, false);
    inv_ord_kernel = kern;
    return kern;
}

fn getScatterRedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (scatter_red_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 23\n#define WITH_SHARED 0\n";
    const kern = try buildKernel("hint8_moe_scatter_red", &.{ "Y_SORTED", "INV_ORD", "SCORES" }, &.{"Y"}, hdr, false);
    scatter_red_kernel = kern;
    return kern;
}

fn getScatterRedSharedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (scatter_red_shared_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 23\n#define WITH_SHARED 1\n";
    const kern = try buildKernel("hint8_moe_scatter_red_shared", &.{ "Y_SORTED", "INV_ORD", "SCORES", "SHARED", "GATE" }, &.{"Y"}, hdr, false);
    scatter_red_shared_kernel = kern;
    return kern;
}

fn getPairTilesKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (pair_tiles_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 28\n";
    const kern = try buildKernel("hint8_moe_pair_tiles", &.{ "TILES", "TCOUNT" }, &.{ "PTILES", "PTCOUNT" }, hdr, false);
    pair_tiles_kernel = kern;
    return kern;
}

fn parseEnvInt(name: [*:0]const u8, default_val: c_int) c_int {
    if (std.c.getenv(name)) |raw| {
        const sl = std.mem.span(raw);
        return std.fmt.parseInt(c_int, sl, 10) catch default_val;
    }
    return default_val;
}

fn resolvePairFlag(env_name: [*:0]const u8, total_pairs: c_int, min_pairs_env: [*:0]const u8) c_int {
    _ = total_pairs;
    _ = min_pairs_env;
    const raw = parseEnvInt(env_name, -1);
    return if (raw == 2) 2 else 1;
}

const PairTilesOut = struct {
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,

    pub fn deinit(self: *PairTilesOut) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.count);
    }
};

fn buildPairTiles(tiles: mlx.mlx_array, tcount: mlx.mlx_array, out_max_tiles: c_int, st: mlx.mlx_stream) !PairTilesOut {
    const kern = try getPairTilesKernel();
    const pkey = PairTilesCfgKey{ .out_max_tiles = out_max_tiles };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const pcfg = g_pair_tiles_cfgs.get(pkey) orelse blk_pt: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const tsh = [_]c_int{out_max_tiles * 4};
        const csh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tsh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &csh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try g_pair_tiles_cfgs.put(std.heap.c_allocator, pkey, c);
        break :blk_pt c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ tiles, tcount };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, pcfg, st));

    var ptiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ptiles);
    var ptcount = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ptcount);
    try mlx.check(mlx.mlx_vector_array_get(&ptiles, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ptcount, ov, 1));
    return .{ .tiles = ptiles, .count = ptcount };
}

fn buildResChunks(tiles: mlx.mlx_array, tcount: mlx.mlx_array, out_max_chunks: c_int, res_tiles: c_int, st: mlx.mlx_stream) !PairTilesOut {
    const kern = try getResChunksKernel();
    const ckey = ResChunksCfgKey{ .out_max_chunks = out_max_chunks, .res_tiles = res_tiles };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const rcfg = g_res_chunks_cfgs.get(ckey) orelse blk_rc: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const tsh = [_]c_int{out_max_chunks * 4};
        const csh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &tsh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &csh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RES_TILES", res_tiles));
        try g_res_chunks_cfgs.put(std.heap.c_allocator, ckey, c);
        break :blk_rc c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ tiles, tcount };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, rcfg, st));

    var ctiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ctiles);
    var ctcount = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ctcount);
    try mlx.check(mlx.mlx_vector_array_get(&ctiles, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ctcount, ov, 1));
    return .{ .tiles = ctiles, .count = ctcount };
}

fn expertPersistEnabled() bool {
    return parseEnvInt("TNX_MOE_EXPERT_PERSIST", 0) != 0;
}

fn s1ResidentEnabled() bool {
    return parseEnvInt("TNX_MOE_S1_RESIDENT", 0) != 0;
}

fn useS1PreGather(is_mapped: bool, total_pairs: c_int) bool {
    if (std.c.getenv("TNX_MOE_S1_PREGATHER")) |v| {
        if (v[0] == '0') return false;
        if (v[0] == '1') return true;
    }
    if (!is_mapped) return true;
    return total_pairs >= parseEnvInt("TNX_MOE_S1_PREGATHER_MIN_PAIRS", 24576);
}

fn s2DirectScatterEnabled() bool {
    return parseEnvInt("TNX_MOE_S2_DIRECT", 0) != 0;
}

fn s1FastEnabled() bool {
    return parseEnvInt("TNX_MOE_S1_FAST", 0) != 0;
}

fn s1DirectFusedMode() c_int {
    const v = parseEnvInt("TNX_MOE_S1_DIRECT_FUSED", 0);
    return if (v == 2) 2 else if (v != 0) 1 else 0;
}

fn s1DirectFusedEnabled() bool {
    return s1DirectFusedMode() != 0;
}

fn s1DirectFusedBm() c_int {
    return if (parseEnvInt("TNX_MOE_S1_DF_BM", 32) == 64) 64 else 32;
}

fn s1DirectFusedTileX() bool {
    return parseEnvInt("TNX_MOE_S1_DF_TILEX", 1) != 0;
}

fn s2FastEnabled() bool {
    return parseEnvInt("TNX_MOE_S2_FAST", 0) != 0;
}

fn s2NoAtomicExplicit() ?bool {
    if (std.c.getenv("TNX_MOE_S2_NO_ATOMIC")) |v| {
        if (v[0] == '0') return false;
        if (v[0] == '1') return true;
    }
    if (std.c.getenv("TNX_MOE_S2_SORTED")) |v| {
        if (v[0] == '0') return false;
        if (v[0] == '1') return true;
    }
    return null;
}

fn useS2NoAtomic(m_rows: c_int, total_pairs: c_int, topk: c_int, k_dim: c_int) bool {
    if (m_rows * topk != total_pairs or topk < 1 or k_dim < 4 or @rem(k_dim, 4) != 0) return false;
    if (s2NoAtomicExplicit()) |explicit_v| return explicit_v;
    return m_rows >= parseEnvInt("TNX_MOE_S2_SORTED_MIN_M", 512);
}

fn getSwigluQuantKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (swiglu_quant_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_swiglu_quant",
        &.{"Y1"},
        &.{ "ACT_Q", "ACT_S" },
        "#define FUSED_MOE_MODE 3\n" ++ SIGN_LUT_HEADER,
        false,
    );
    swiglu_quant_kernel = kern;
    return kern;
}

fn getStage1GemvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_gemv_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage1_swiglu_rot",
        &.{ "X_ROT", "W_GU", "WS_GU", "INDS" },
        &.{"ACT_ROT"},
        "#define FUSED_MOE_MODE 4\n#define WITH_SHARED 0\n" ++ SIGN_LUT_HEADER,
        false,
    );
    stage1_gemv_kernel = kern;
    return kern;
}

fn getStage1GemvSharedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_gemv_shared_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage1_swiglu_rot_shared",
        &.{ "X_ROT", "W_GU", "WS_GU", "INDS", "W_SGU", "WS_SGU" },
        &.{"ACT_ROT"},
        "#define FUSED_MOE_MODE 4\n#define WITH_SHARED 1\n" ++ SIGN_LUT_HEADER,
        false,
    );
    stage1_gemv_shared_kernel = kern;
    return kern;
}

fn getStage1GemvV24Kernel(with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (with_shared) {
        if (stage1_gemv_v24_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_gemv_stage1_with_shared",
            &.{ "X_ROT", "W_GU", "WS_GU", "INDS", "W_SGU", "WS_SGU" },
            &.{"Y1"},
            "#define FUSED_MOE_MODE 24\n#define WITH_SHARED 1\n",
            false,
        );
        stage1_gemv_v24_kernel = kern;
        return kern;
    }
    if (stage1_gemv_v24_routed_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage1_v24",
        &.{ "X_ROT", "W_GU", "WS_GU", "INDS" },
        &.{"Y1"},
        "#define FUSED_MOE_MODE 24\n#define WITH_SHARED 0\n",
        false,
    );
    stage1_gemv_v24_routed_kernel = kern;
    return kern;
}

fn getStage2GemvKernel(with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (with_shared) {
        if (stage2_gemv_shared_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_gemv_stage2_weighted_sum_shared",
            &.{ "ACT_ROT", "W_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            "#define FUSED_MOE_MODE 5\n#define WITH_SHARED 1\n",
            false,
        );
        stage2_gemv_shared_kernel = kern;
        return kern;
    }
    if (stage2_gemv_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage2_weighted_sum",
        &.{ "ACT_ROT", "W_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 5\n#define WITH_SHARED 0\n",
        false,
    );
    stage2_gemv_kernel = kern;
    return kern;
}

fn getStage1DedupKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_dedup_kernel) |kern| return kern;
    const kern = try buildKernel(
        "tnx_moe_gemv_s1_dedup_b256",
        &.{ "X_ROT", "W_GU", "WS_GU", "INDS" },
        &.{"Y1"},
        "#define FUSED_MOE_MODE 39\n",
        false,
    );
    stage1_dedup_kernel = kern;
    return kern;
}

fn getStage2DedupKernel(with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (with_shared) {
        if (stage2_dedup_shared_kernel) |kern| return kern;
        const kern = try buildKernel(
            "tnx_moe_gemv_s2_dedup_wsum_shared",
            &.{ "ACT_ROT", "W_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            "#define FUSED_MOE_MODE 38\n#define WITH_SHARED 1\n",
            false,
        );
        stage2_dedup_shared_kernel = kern;
        return kern;
    }
    if (stage2_dedup_kernel) |kern| return kern;
    const kern = try buildKernel(
        "tnx_moe_gemv_s2_dedup_wsum",
        &.{ "ACT_ROT", "W_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 38\n#define WITH_SHARED 0\n",
        false,
    );
    stage2_dedup_kernel = kern;
    return kern;
}

fn getStage2GemvInlineSharedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_gemv_inline_shared_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage2_weighted_sum_inline_shared",
        &.{ "ACT_ROT", "W_DN", "WS_DN", "INDS", "SCORES", "W_SDN", "WS_SDN", "GATE" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 5\n#define WITH_SHARED 2\n",
        false,
    );
    stage2_gemv_inline_shared_kernel = kern;
    return kern;
}

fn getStage1GemvI8Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_gemv_i8_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_b256_i8",
        &.{ "XQ", "XS", "W", "WS", "INDS" },
        &.{"Y"},
        "#define FUSED_MOE_MODE 15\n",
        false,
    );
    stage1_gemv_i8_kernel = kern;
    return kern;
}

fn getStage2GemvI8Kernel(with_shared: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (with_shared) {
        if (stage2_gemv_i8_shared_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_gemv_stage2_weighted_sum_shared_i8",
            &.{ "ACT_Q", "ACT_S", "W_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            "#define FUSED_MOE_MODE 16\n#define WITH_SHARED 1\n",
            false,
        );
        stage2_gemv_i8_shared_kernel = kern;
        return kern;
    }
    if (stage2_gemv_i8_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage2_weighted_sum_i8",
        &.{ "ACT_Q", "ACT_S", "W_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 16\n#define WITH_SHARED 0\n",
        false,
    );
    stage2_gemv_i8_kernel = kern;
    return kern;
}

fn getSwigluRotKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (swiglu_rot_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_swiglu_rot",
        &.{"Y1"},
        &.{"ACT_ROT"},
        "#define FUSED_MOE_MODE 6\n" ++ SIGN_LUT_HEADER,
        false,
    );
    swiglu_rot_kernel = kern;
    return kern;
}

fn getRouteTilesKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (route_tiles_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_route_tiles_b256",
        &.{"INDS"},
        &.{ "TILES", "TCOUNT", "RMAP", "ORDER" },
        "#define FUSED_MOE_MODE 7\n#include <metal_atomic>\n",
        false,
    );
    route_tiles_kernel = kern;
    return kern;
}

fn getRouteHistKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (route_hist_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_route_hist_b256",
        &.{"INDS"},
        &.{ "TG_CNT", "SG_OFF" },
        "#define FUSED_MOE_MODE 8\n#include <metal_atomic>\n",
        false,
    );
    route_hist_kernel = kern;
    return kern;
}

fn getRouteScanKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (route_scan_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_route_scan_b256",
        &.{"TG_CNT"},
        &.{ "TILES", "TCOUNT", "TG_BASE" },
        "#define FUSED_MOE_MODE 9\n",
        false,
    );
    route_scan_kernel = kern;
    return kern;
}

fn getRouteScatterKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (route_scatter_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_route_scatter_b256",
        &.{ "INDS", "TG_BASE", "SG_OFF" },
        &.{ "RMAP", "ORDER" },
        "#define FUSED_MOE_MODE 10\n#include <metal_atomic>\n",
        false,
    );
    route_scatter_kernel = kern;
    return kern;
}

fn getGroupSmallMKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (group_small_m_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_group_small_m",
        &.{"INDS"},
        &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR" },
        "#define FUSED_MOE_MODE 11\n#include <metal_atomic>\n",
        false,
    );
    group_small_m_kernel = kern;
    return kern;
}

fn getGroupedGemvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (grouped_gemv_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_grouped_gemv_b256",
        &.{ "X_ROT", "W", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" },
        &.{"Y"},
        "#define FUSED_MOE_MODE 12\n",
        false,
    );
    grouped_gemv_kernel = kern;
    return kern;
}

fn getSumTopKKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk",
        &.{"Y_PAIRS"},
        &.{"OUT"},
        "#define FUSED_MOE_MODE 13\n",
        false,
    );
    sum_topk_kernel = kern;
    return kern;
}

fn getGroupedGemvV2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (grouped_gemv_v2_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_grouped_gemv_v2_b256",
        &.{ "X_ROT", "W", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" },
        &.{"Y"},
        "#define FUSED_MOE_MODE 42\n",
        false,
    );
    grouped_gemv_v2_kernel = kern;
    return kern;
}

fn getSumTopKSharedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_shared_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_shared",
        &.{ "Y_PAIRS", "SHARED", "GATE" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 43\n",
        false,
    );
    sum_topk_shared_kernel = kern;
    return kern;
}

fn getAddSharedGateKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (add_shared_gate_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_add_shared_gate",
        &.{ "ROUTED", "SHARED", "GATE" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 14\n",
        false,
    );
    add_shared_gate_kernel = kern;
    return kern;
}

fn getRotRouterGateKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_router_gate_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_rot_router_gate",
        &.{ "X", "W_R", "W_SG" },
        &.{ "X_ROT", "R_LOGITS", "SG_LOGIT" },
        "#define FUSED_MOE_MODE 17\n" ++ SIGN_LUT_HEADER,
        false,
    );
    rot_router_gate_kernel = kern;
    return kern;
}

fn getRotRouterGateSharedMKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_router_gate_shared_m_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_rot_router_gate_shared_m",
        &.{ "X", "W_R", "W_SG" },
        &.{ "X_ROT", "R_LOGITS", "SG_LOGIT" },
        "#define FUSED_MOE_MODE 40\n" ++ SIGN_LUT_HEADER,
        false,
    );
    rot_router_gate_shared_m_kernel = kern;
    return kern;
}

fn getStage1SharedMKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_shared_m_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_gemv_stage1_with_shared_m",
        &.{ "X_ROT", "W_GU", "WS_GU", "INDS", "W_SGU", "WS_SGU" },
        &.{"Y1"},
        "#define FUSED_MOE_MODE 41\n",
        false,
    );
    stage1_shared_m_kernel = kern;
    return kern;
}

fn getRouterTopKGateKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (router_topk_gate_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_router_topk_gate",
        &.{ "X", "W_R", "W_SG" },
        &.{ "INDS", "SCORES", "SG_LOGIT" },
        "#define FUSED_MOE_MODE 27\n",
        false,
    );
    router_topk_gate_kernel = kern;
    return kern;
}

fn getDenseStage1Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (dense_stage1_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 18\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_dense_stage1_swiglu_quant_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    dense_stage1_kernel = kern;
    return kern;
}

fn getDenseStage1FastKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (dense_stage1_fast_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 33\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_dense_stage1_fast_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    dense_stage1_fast_kernel = kern;
    return kern;
}

fn getRouterTopKGatePrefillKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (router_topk_gate_prefill_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 34\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_router_topk_gate_prefill",
        &.{ "X", "W_R", "W_SG" },
        &.{ "INDS", "SCORES", "SG_LOGIT" },
        hdr,
        false,
    );
    router_topk_gate_prefill_kernel = kern;
    return kern;
}

fn getRouterTopKGatePrefillI8Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (router_topk_gate_prefill_i8_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 35\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "tnx_moe_router_topk_gate_prefill_i8",
        &.{ "XQ", "XS", "WR_Q", "WR_S", "WSG_ROT" },
        &.{ "INDS", "SCORES", "SG_LOGIT" },
        hdr,
        false,
    );
    router_topk_gate_prefill_i8_kernel = kern;
    return kern;
}

pub const GroupSmallMOut = struct {
    active_exp: mlx.mlx_array,
    exp_off: mlx.mlx_array,
    num_active: mlx.mlx_array,
    sorted_pair: mlx.mlx_array,
    max_u: c_int,

    pub fn deinit(self: *GroupSmallMOut) void {
        _ = mlx.mlx_array_free(self.active_exp);
        _ = mlx.mlx_array_free(self.exp_off);
        _ = mlx.mlx_array_free(self.num_active);
        _ = mlx.mlx_array_free(self.sorted_pair);
    }
};

/// Groups up to 256 `(token, topk)` pairs by unique expert index (`E <= 256`).
pub fn moeGroupSmallM(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    st: mlx.mlx_stream,
) !GroupSmallMOut {
    if (e_cnt < 1 or e_cnt > 256 or total_pairs < 1 or total_pairs > 256) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    var inds_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u);
    if (ind_dt == .uint32) {
        try mlx.check(mlx.mlx_array_set(&inds_u, inds_u32));
    } else {
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
    }

    const max_u = @min(e_cnt, total_pairs);
    const kern = try getGroupSmallMKernel();
    const key = GroupSmallMCfgKey{ .total_pairs = total_pairs, .e_cnt = e_cnt, .max_u = max_u };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_group_sm_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const ae_sh = [_]c_int{max_u};
        const off_sh = [_]c_int{max_u + 1};
        const one_sh = [_]c_int{1};
        const pair_sh = [_]c_int{total_pairs};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ae_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &off_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAX_U", max_u));
        try g_group_sm_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{inds_u};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var active_exp = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(active_exp);
    var exp_off = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(exp_off);
    var num_active = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(num_active);
    var sorted_pair = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sorted_pair);
    try mlx.check(mlx.mlx_vector_array_get(&active_exp, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&exp_off, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&num_active, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 3));
    return .{ .active_exp = active_exp, .exp_off = exp_off, .num_active = num_active, .sorted_pair = sorted_pair, .max_u = max_u };
}

/// Expert-grouped HINT8 B256F GEMV (`W [E, N, K]` int8, `WS [E, N, K/256]` f32) loading each active expert once.
pub fn moeGroupedGemvB256(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n_out: c_int,
    k_dim: c_int,
    topk: c_int,
    is_stage1: bool,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n_out < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .int8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;

    var dummy_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy_sc);
    const scores_arr = if (scores_opt) |sc| blk_s: {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, sc, &[_]c_int{total_pairs}, 1, st));
        dummy_sc = flat;
        break :blk_s flat;
    } else blk_d: {
        var one: f32 = 1.0;
        dummy_sc = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
        break :blk_d dummy_sc;
    };
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const kern = try getGroupedGemvKernel();
    const key = GroupedH8CfgKey{ .total_pairs = total_pairs, .n_out = n_out, .k_dim = k_dim, .topk = topk, .is_stage1 = is_stage1, .apply_score = scores_opt != null, .max_u = grp.max_u, .x_dt = x_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_grouped_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_pairs, n_out };
        const n_blocks = @divTrunc(n_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, grp.max_u, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(scores_opt != null)));
        try g_grouped_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ws, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Deterministic float32-accumulated reduction of `Y_PAIRS [M * TOPK, K_OUT]` -> `OUT [M, K_OUT]`.
pub fn moeSumTopK(
    y_pairs: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or k_out < 1 or topk < 1) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(y_pairs);
    if (in_dt != .float32 and in_dt != .bfloat16 and in_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;

    const kern = try getSumTopKKernel();
    const key = SumTopKCfgKey{ .m_rows = m_rows, .k_out = k_out, .topk = topk, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_sum_topk_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const grid_x = @divTrunc(k_out + 255, 256) * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try g_sum_topk_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{y_pairs};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Expert-grouped small-M V2 HINT8 B256F GEMV (single-pass up to 8 pairs, double-buffered uint4 weights).
pub fn moeGroupedGemvV2B256(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n_out: c_int,
    k_dim: c_int,
    topk: c_int,
    is_stage1: bool,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n_out < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .int8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;

    var dummy_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy_sc);
    const scores_arr = if (scores_opt) |sc| blk_s: {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, sc, &[_]c_int{total_pairs}, 1, st));
        dummy_sc = flat;
        break :blk_s flat;
    } else blk_d: {
        var one: f32 = 1.0;
        dummy_sc = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
        break :blk_d dummy_sc;
    };
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const kern = try getGroupedGemvV2Kernel();
    const key = GroupedH8CfgKey{ .total_pairs = total_pairs, .n_out = n_out, .k_dim = k_dim, .topk = topk, .is_stage1 = is_stage1, .apply_score = scores_opt != null, .max_u = grp.max_u, .x_dt = x_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_grouped_v2_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_pairs, n_out };
        const n_blocks = @divTrunc(n_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, grp.max_u, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(scores_opt != null)));
        try g_grouped_v2_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ws, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}

/// Fused vectorized topk reduction + shared expert sigmoid-gated residual add (`Y_PAIRS [M*topk, K]` + `SHARED [M, K]` * sigmoid(GATE)).
pub fn moeSumTopKWithShared(
    y_pairs: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or k_out < 4 or @rem(k_out, 4) != 0 or topk < 1) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(y_pairs);
    const sh_dt = mlx.mlx_array_dtype(shared_down);
    const gt_dt = mlx.mlx_array_dtype(gate_logit);
    if ((in_dt != .float32 and in_dt != .bfloat16 and in_dt != .float16) or
        (sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
        (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) or
        (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16))
    {
        return error.TurboNaxBadShape;
    }

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    const gsh = mlx.getShape(gate_logit);
    if (gsh.len == 1 and gsh[0] == m_rows) {
        try mlx.check(mlx.mlx_array_set(&gate_1d, gate_logit));
    } else {
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, st));
    }

    const kern = try getSumTopKSharedKernel();
    const key = SumTopKSharedCfgKey{ .m_rows = m_rows, .k_out = k_out, .topk = topk, .in_dt = in_dt, .sh_dt = sh_dt, .gt_dt = gt_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_sum_topk_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const c4_tot = @divExact(k_out, 4);
        const tg_x = @min(@as(c_int, 256), c4_tot);
        const grid_x = @divTrunc(c4_tot + tg_x - 1, tg_x) * tg_x;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IN_T", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SH_T", sh_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "GT_T", gt_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try g_sum_topk_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ y_pairs, shared_down, gate_1d };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused MoE Stage-2 residual add + shared sigmoid gate:
/// `OUT[row, col] = routed[row, col] + shared_down[row, col] * sigmoid(gate_logit[row])`.
pub fn moeAddSharedGate(
    routed: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or k_dim < 4 or @rem(k_dim, 4) != 0) return error.TurboNaxBadShape;
    const rt_dt = mlx.mlx_array_dtype(routed);
    const sh_dt = mlx.mlx_array_dtype(shared_down);
    const gt_dt = mlx.mlx_array_dtype(gate_logit);
    if ((rt_dt != .float32 and rt_dt != .bfloat16 and rt_dt != .float16) or
        (sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
        (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) or
        (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16))
    {
        return error.TurboNaxBadShape;
    }

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    const gsh = mlx.getShape(gate_logit);
    if (gsh.len == 1 and gsh[0] == m_rows) {
        try mlx.check(mlx.mlx_array_set(&gate_1d, gate_logit));
    } else {
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, st));
    }

    const vec_w: c_int = if (@rem(k_dim, 8) == 0) 8 else 4;
    const kern = try getAddSharedGateKernel();
    const key = AddSharedCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .rt_dt = rt_dt, .sh_dt = sh_dt, .out_dt = out_dt, .vec_w = vec_w };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_add_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_dim };
        const c_tot = @divExact(k_dim, vec_w);
        const tg_x = @min(@as(c_int, 256), c_tot);
        const grid_x = @divTrunc(c_tot + tg_x - 1, tg_x) * tg_x;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "RT_T", rt_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SH_T", sh_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_DIM", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VEC_W", vec_w));
        try g_add_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ routed, shared_down, gate_1d };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused Stage-2 f32 accumulator finalizer + shared expert sigmoid-gated residual add -> `out_dt`.
pub fn moeFinalizeF32AddShared(
    routed_f32: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(routed_f32) != .float32) return error.TurboNaxBadShape;
    return moeAddSharedGate(routed_f32, shared_down, gate_logit, m_rows, k_dim, out_dt, st);
}

fn reduceSlotScatter(
    y_slots: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_strip: c_int,
    k_full: c_int,
    n_off: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const with_shared = shared_down_opt != null and gate_opt != null;
    const slot_dt = mlx.mlx_array_dtype(y_slots);
    const sh_dt: mlx.mlx_dtype = if (with_shared) mlx.mlx_array_dtype(shared_down_opt.?) else .bfloat16;
    const vec_w: c_int = if (slot_dt == .bfloat16 and out_dt == .bfloat16 and @rem(k_strip, 16) == 0 and @divExact(k_strip, 16) >= 32) 16 else if (@rem(k_strip, 8) == 0 and @divExact(k_strip, 8) >= 32) 8 else 4;
    const c_tot = @divExact(k_strip, vec_w);
    const tg_x: c_int = @min(@as(c_int, 256), c_tot);
    const tg_y: c_int = if (tg_x == 32) 4 else if (tg_x == 64) 2 else 1;
    const kern = try getSlotReduceKernel(with_shared);
    const key = SlotReduceCfgKey{
        .m_rows = m_rows,
        .k_strip = k_strip,
        .k_full = k_full,
        .n_off = n_off,
        .topk = topk,
        .slot_dt = slot_dt,
        .sh_dt = sh_dt,
        .out_dt = out_dt,
        .vec_w = vec_w,
        .tg_x = tg_x,
        .tg_y = tg_y,
        .with_shared = with_shared,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_slot_reduce_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_strip };
        const grid_x = @divTrunc(c_tot + tg_x - 1, tg_x) * tg_x;
        const grid_y = @divTrunc(m_rows + tg_y - 1, tg_y) * tg_y;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SLOT_T", slot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", out_dt));
        if (with_shared) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SH_T", sh_dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_ROWS", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_STRIP", k_strip));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_FULL", k_full));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OFF", n_off));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VEC_W", vec_w));
        try g_slot_reduce_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (with_shared) {
        var gate_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_1d);
        const gsh = mlx.getShape(gate_opt.?);
        if (gsh.len == 1 and gsh[0] == m_rows) {
            try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
        } else {
            try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, st));
        }
        const ins = [_]mlx.mlx_array{ y_slots, shared_down_opt.?, gate_1d };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
        try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    } else {
        const ins = [_]mlx.mlx_array{y_slots};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
        try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    }
    return out;
}

fn finalizeDetI32Impl(
    y_acc: mlx.mlx_array,
    y_hi_opt: ?mlx.mlx_array,
    ht_key_opt: ?mlx.mlx_array,
    ht_val_opt: ?mlx.mlx_array,
    ovf_mask_opt: ?mlx.mlx_array,
    y_ovf_opt: ?mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    det_mode: u8,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const with_shared = shared_down_opt != null and gate_opt != null;
    const sh_dt: mlx.mlx_dtype = if (with_shared) mlx.mlx_array_dtype(shared_down_opt.?) else .bfloat16;
    const vec_w: c_int = if (@rem(k_dim, 8) == 0 and @divExact(k_dim, 8) >= 32) 8 else 4;
    const c_tot = @divExact(k_dim, vec_w);
    const tg_x: c_int = @min(@as(c_int, 256), c_tot);
    const tg_y: c_int = if (tg_x == 32) 4 else if (tg_x == 64) 2 else 1;
    const kern = try getDetI32FinKernel(det_mode, with_shared);
    const key = DetI32FinCfgKey{
        .m_rows = m_rows,
        .k_out = k_dim,
        .sh_dt = sh_dt,
        .out_dt = out_dt,
        .vec_w = vec_w,
        .tg_x = tg_x,
        .tg_y = tg_y,
        .det_mode = det_mode,
        .with_shared = with_shared,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_det_i32_fin_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_dim };
        const grid_x = @divTrunc(c_tot + tg_x - 1, tg_x) * tg_x;
        const grid_y = @divTrunc(m_rows + tg_y - 1, tg_y) * tg_y;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", out_dt));
        if (with_shared) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SH_T", sh_dt));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VEC_W", vec_w));
        try g_det_i32_fin_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const gsh = mlx.getShape(gate_opt.?);
        if (gsh.len == 1 and gsh[0] == m_rows) {
            try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
        } else {
            try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, st));
        }
    }

    var ins_buf: [7]mlx.mlx_array = undefined;
    var n_ins: usize = 0;
    ins_buf[n_ins] = y_acc;
    n_ins += 1;
    if (det_mode == 4 or det_mode == 5) {
        ins_buf[n_ins] = ht_key_opt.?;
        ins_buf[n_ins + 1] = ht_val_opt.?;
        ins_buf[n_ins + 2] = ovf_mask_opt.?;
        ins_buf[n_ins + 3] = y_ovf_opt.?;
        n_ins += 4;
    } else if (det_mode == 2) {
        ins_buf[n_ins] = y_hi_opt.?;
        ins_buf[n_ins + 1] = y_ovf_opt.?;
        ins_buf[n_ins + 2] = ovf_mask_opt.?;
        n_ins += 3;
    }
    if (with_shared) {
        ins_buf[n_ins] = shared_down_opt.?;
        ins_buf[n_ins + 1] = gate_1d;
        n_ins += 2;
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const iv = mlx.mlx_vector_array_new_data(&ins_buf, n_ins);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn finalizeDetI32(
    y_acc: mlx.mlx_array,
    y_hi_opt: ?mlx.mlx_array,
    y_ovf_opt: ?mlx.mlx_array,
    y_row_ovf_opt: ?mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    dual: bool,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return finalizeDetI32Impl(
        y_acc,
        y_hi_opt,
        null,
        null,
        y_row_ovf_opt,
        y_ovf_opt,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        if (dual) 2 else 1,
        out_dt,
        st,
    );
}

fn finalizeDetI32Sparse(
    y_acc: mlx.mlx_array,
    ht_key: mlx.mlx_array,
    ht_val: mlx.mlx_array,
    ovf_mask: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return finalizeDetI32Impl(
        y_acc,
        null,
        ht_key,
        ht_val,
        ovf_mask,
        y_ovf,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        4,
        out_dt,
        st,
    );
}

/// Returns true when `TNX_MOE_S2_DET_I32 == 5` (compact-log deterministic Stage-2 accumulator).
pub fn isDet5Active() bool {
    return parseEnvInt("TNX_MOE_S2_DET_I32", 0) == 5;
}

/// Intermediate Stage-2 outputs for deferred `DET_I32=5` finalization inside `HC_MODE=15`.
pub const Det5Deferred = struct {
    y_acc: mlx.mlx_array = .{ .ctx = null },
    ht_key: mlx.mlx_array = .{ .ctx = null },
    ht_val: mlx.mlx_array = .{ .ctx = null },
    ovf_bloom: mlx.mlx_array = .{ .ctx = null },
    ht_stat: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *Det5Deferred) void {
        if (self.y_acc.ctx != null) _ = mlx.mlx_array_free(self.y_acc);
        if (self.ht_key.ctx != null) _ = mlx.mlx_array_free(self.ht_key);
        if (self.ht_val.ctx != null) _ = mlx.mlx_array_free(self.ht_val);
        if (self.ovf_bloom.ctx != null) _ = mlx.mlx_array_free(self.ovf_bloom);
        if (self.ht_stat.ctx != null) _ = mlx.mlx_array_free(self.ht_stat);
        self.* = .{};
    }
};

const Det5Table = struct {
    ht_key: mlx.mlx_array,
    ht_val: mlx.mlx_array,
    ovf_bloom: mlx.mlx_array,
    ht_stat: mlx.mlx_array,
};

fn buildDet5Table(
    ovf_idx: mlx.mlx_array,
    ovf_val: mlx.mlx_array,
    ovf_cnt: mlx.mlx_array,
    st: mlx.mlx_stream,
) !Det5Table {
    const k_bt = try getDet5BuildTableKernel();
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const c_bt = det5_build_table_cfg orelse blk_bt: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const ht_sh = [_]c_int{131072};
        const bloom_sh = [_]c_int{4096};
        const stat_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &bloom_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &stat_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 65536, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        det5_build_table_cfg = c;
        break :blk_bt c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const bt_ins = [_]mlx.mlx_array{ ovf_idx, ovf_val, ovf_cnt };
    const bt_iv = mlx.mlx_vector_array_new_data(&bt_ins, bt_ins.len);
    defer _ = mlx.mlx_vector_array_free(bt_iv);
    var bt_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(bt_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&bt_ov, k_bt, bt_iv, c_bt, st));

    var ht_key = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ht_key);
    var ht_val = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ht_val);
    var ovf_bloom = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ovf_bloom);
    var ht_stat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ht_stat);
    try mlx.check(mlx.mlx_vector_array_get(&ht_key, bt_ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ht_val, bt_ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&ovf_bloom, bt_ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&ht_stat, bt_ov, 3));
    return .{
        .ht_key = ht_key,
        .ht_val = ht_val,
        .ovf_bloom = ovf_bloom,
        .ht_stat = ht_stat,
    };
}

/// Finalizes a pre-built `Det5Deferred` state (`MODE 45`), optionally adding `shared_down * sigmoid(gate)`.
pub fn finalizeDetI32Det5Prepared(
    y_acc: mlx.mlx_array,
    ht_key: mlx.mlx_array,
    ht_val: mlx.mlx_array,
    ovf_bloom: mlx.mlx_array,
    ht_stat: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return finalizeDetI32Impl(
        y_acc,
        null,
        ht_key,
        ht_val,
        ovf_bloom,
        ht_stat,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        5,
        out_dt,
        st,
    );
}

fn finalizeDetI32Det5(
    y_acc: mlx.mlx_array,
    ovf_idx: mlx.mlx_array,
    ovf_val: mlx.mlx_array,
    ovf_cnt: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const tbl = try buildDet5Table(ovf_idx, ovf_val, ovf_cnt, st);
    defer _ = mlx.mlx_array_free(tbl.ht_key);
    defer _ = mlx.mlx_array_free(tbl.ht_val);
    defer _ = mlx.mlx_array_free(tbl.ovf_bloom);
    defer _ = mlx.mlx_array_free(tbl.ht_stat);

    return finalizeDetI32Det5Prepared(
        y_acc,
        tbl.ht_key,
        tbl.ht_val,
        tbl.ovf_bloom,
        tbl.ht_stat,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        out_dt,
        st,
    );
}

fn addDetI32Outputs(c: mlx.mlx_fast_metal_kernel_config, m_rows: c_int, k_dim: c_int, det_mode: u8) !void {
    const osh = [_]c_int{ m_rows, k_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
    if (det_mode == 2) {
        const ovf_sh = [_]c_int{1};
        const row_ovf_sh = [_]c_int{@divTrunc(m_rows + 31, 32)};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &row_ovf_sh, 1, .uint32));
    } else if (det_mode == 4) {
        const ht_sh = [_]c_int{524288};
        const mask_words: c_int = @intCast(@divTrunc(@as(i64, m_rows) * @as(i64, k_dim) + 2047, 2048));
        const mask_sh = [_]c_int{mask_words};
        const ovf_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &mask_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
    } else if (det_mode == 5) {
        const ovf_sh = [_]c_int{65536};
        const cnt_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &cnt_sh, 1, .uint32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
}

fn dispatchDetI32Finalize(
    out_vec: mlx.mlx_vector_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    det_mode: u8,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    var y_acc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_acc);
    try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
    if (det_mode == 5) {
        var ovf_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_idx);
        var ovf_val = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_val);
        var ovf_cnt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_cnt);
        try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_val, out_vec, 2));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_cnt, out_vec, 3));
        return try finalizeDetI32Det5(y_acc, ovf_idx, ovf_val, ovf_cnt, shared_down_opt, gate_opt, m_rows, k_dim, out_dt, st);
    }
    if (det_mode == 4) {
        var ht_key = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ht_key);
        var ht_val = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ht_val);
        var ovf_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ovf_mask);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&ht_key, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&ht_val, out_vec, 2));
        try mlx.check(mlx.mlx_vector_array_get(&ovf_mask, out_vec, 3));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 4));
        return try finalizeDetI32Sparse(y_acc, ht_key, ht_val, ovf_mask, y_ovf, shared_down_opt, gate_opt, m_rows, k_dim, out_dt, st);
    }
    if (det_mode == 2) {
        var y_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_hi);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        var y_row_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_row_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&y_hi, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 2));
        try mlx.check(mlx.mlx_vector_array_get(&y_row_ovf, out_vec, 3));
        return try finalizeDetI32(y_acc, y_hi, y_ovf, y_row_ovf, shared_down_opt, gate_opt, m_rows, k_dim, true, out_dt, st);
    }
    return try finalizeDetI32(y_acc, null, null, null, shared_down_opt, gate_opt, m_rows, k_dim, false, out_dt, st);
}

pub const RouteTilesOut = struct {
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,
    rmap: mlx.mlx_array,
    order: mlx.mlx_array,
    max_tiles: c_int,

    pub fn deinit(self: *RouteTilesOut) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.count);
        _ = mlx.mlx_array_free(self.rmap);
        _ = mlx.mlx_array_free(self.order);
    }
};

/// Single-TG (<=8192 pairs) or 16-TG parallel (>8192 pairs) GPU counting sort + BM=64 tile scan for `E <= 256` experts.
pub fn moeRouteTilesB256(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    st: mlx.mlx_stream,
) !RouteTilesOut {
    return moeRouteTilesB256Bm(inds_u32, total_pairs, e_cnt, topk, 64, st);
}

/// Single-TG (<=8192 pairs) or 16-TG parallel (>8192 pairs) GPU counting sort + configurable `bm_tile` (32, 64, or 128) tile scan for `E <= 256` experts.
pub fn moeRouteTilesB256Bm(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !RouteTilesOut {
    if (e_cnt < 1 or e_cnt > 256 or topk < 1 or total_pairs < 1) return error.TurboNaxBadShape;
    if (bm_tile != 32 and bm_tile != 64 and bm_tile != 128) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(inds_u32) != .uint32) return error.TurboNaxBadShape;
    const bm: c_int = bm_tile;
    const max_tiles = @divTrunc(total_pairs + bm - 1, bm) + @min(e_cnt, total_pairs);

    if (total_pairs <= 8192) {
        const kern = try getRouteTilesKernel();
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);

        const tile_sh = [_]c_int{max_tiles * 4};
        const one_sh = [_]c_int{1};
        const pair_sh = [_]c_int{total_pairs};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tile_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "BM", bm));

        const ins = [_]mlx.mlx_array{inds_u32};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

        var tiles = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiles);
        var count = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(count);
        var rmap = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(rmap);
        var order = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(order);
        try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&count, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&rmap, ov, 2));
        try mlx.check(mlx.mlx_vector_array_get(&order, ov, 3));
        return .{ .tiles = tiles, .count = count, .rmap = rmap, .order = order, .max_tiles = max_tiles };
    }

    const ntg: c_int = 16;
    const tg_sh = [_]c_int{ntg * e_cnt};
    const sg_sh = [_]c_int{ntg * 16 * e_cnt};
    const tile_sh = [_]c_int{max_tiles * 4};
    const one_sh = [_]c_int{1};
    const pair_sh = [_]c_int{total_pairs};

    // 1. Histogram across 16 threadgroups
    var tg_cnt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tg_cnt);
    var sg_off = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_off);
    {
        const kern = try getRouteHistKernel();
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tg_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &sg_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, ntg * 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "NTG", ntg));

        const ins = [_]mlx.mlx_array{inds_u32};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
        try mlx.check(mlx.mlx_vector_array_get(&tg_cnt, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sg_off, ov, 1));
    }

    // 2. Prefix sum across 16 TGs + BM=64 tile emission
    var tiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tiles);
    var count = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(count);
    var tg_base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tg_base);
    {
        const kern = try getRouteScanKernel();
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tile_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tg_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "BM", bm));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "NTG", ntg));

        const ins = [_]mlx.mlx_array{tg_cnt};
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
        try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&count, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&tg_base, ov, 2));
    }

    // 3. Parallel scatter across 16 threadgroups
    var rmap = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rmap);
    var order = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(order);
    {
        const kern = try getRouteScatterKernel();
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, ntg * 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "NTG", ntg));

        const ins = [_]mlx.mlx_array{ inds_u32, tg_base, sg_off };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
        try mlx.check(mlx.mlx_vector_array_get(&rmap, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&order, ov, 1));
    }

    return .{ .tiles = tiles, .count = count, .rmap = rmap, .order = order, .max_tiles = max_tiles };
}

/// Fused SwiGLU (`y1 [total_pairs, 2 * inter]`) + `splitmix64` sign + `H=256` FWHT -> pre-rotated `act_rot [total_pairs, inter]` (`out_dt`).
pub fn swigluRotHint8(
    y1: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const sh = mlx.getShape(y1);
    if (sh.len != 2 or sh[0] < 1 or sh[1] < 512 or @rem(sh[1], 512) != 0) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(y1);
    if (in_dt != .bfloat16 and in_dt != .float16 and in_dt != .float32) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    const total_pairs = sh[0];
    const inter = @divExact(sh[1], 2);
    const nb_inter = @divExact(inter, 256);

    const kern = try getSwigluRotKernel();
    const key = SwigluRotCfgKey{ .total_pairs = total_pairs, .inter = inter, .in_dt = in_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_swiglu_rot_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_pairs, inter };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 32, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IN_T", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try g_swiglu_rot_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{y1};
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_rot);
    try mlx.check(mlx.mlx_vector_array_get(&act_rot, out_vec, 0));
    return act_rot;
}

/// Fused Stage-1 cooperative NAX GEMM (`BM=64`, `block_inter=256`, `I8-H256-B256F`) + SwiGLU +
/// `splitmix64` sign + `H=256` FWHT + symmetric int8 quantization (`F`), directly emitting
/// `(act_q [total_pairs, inter] int8, act_s [inter / 256, total_pairs] f32)`.
pub fn coopGemmStage1SwigluQuantB256(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    st: mlx.mlx_stream,
) !QuantI8 {
    return coopGemmStage1SwigluQuantB256Bm(xq, w_gu, xs, ws_gu, tiles, tcount, rmap, total_pairs, max_tiles, inter, k_dim, is_mapped, 64, st);
}

const Stage1Opts = struct {
    split_override: ?bool = null,
    pre_override: ?bool = null,
};

fn resolveS1Split(bm_tile: c_int, total_pairs: c_int, persist_s1: bool) bool {
    if (bm_tile < 64) return false;
    const split_env = parseEnvInt("TNX_MOE_S1_SPLIT", -1);
    const split_req = if (split_env >= 0) (split_env != 0) else (persist_s1 and (parseEnvInt("TNX_MOE_S1_SPLIT_PERSIST", 1) != 0));
    if (!split_req) return false;
    const max_pairs = parseEnvInt("TNX_MOE_S1_SPLIT_MAX_PAIRS", 0);
    return max_pairs <= 0 or total_pairs <= max_pairs;
}

/// Fused Stage-1 cooperative NAX GEMM with explicit tile height `bm_tile` (`32`, `64`, or `128`).
pub fn coopGemmStage1SwigluQuantB256Bm(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    return coopGemmStage1SwigluQuantB256BmOpts(xq, w_gu, xs, ws_gu, tiles, tcount, rmap, total_pairs, max_tiles, inter, k_dim, is_mapped, bm_tile, .{}, st);
}

fn coopGemmStage1SwigluQuantB256BmOpts(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    bm_tile: c_int,
    opts: Stage1Opts,
    st: mlx.mlx_stream,
) !QuantI8 {
    if (total_pairs < 1 or max_tiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (bm_tile != 32 and bm_tile != 64 and bm_tile != 128) return error.TurboNaxBadShape;
    const can_pre = !is_mapped or (mlx.mlx_array_ndim(xq) == 2 and mlx.mlx_array_ndim(xs) == 2 and mlx.mlx_array_shape(xq)[0] == mlx.mlx_array_shape(xs)[1]);
    if (bm_tile == 128 and !can_pre) return error.TurboNaxBadShape;
    const df_mode = s1DirectFusedMode();
    const use_direct_fused = is_mapped and can_pre and bm_tile == 64 and (opts.pre_override == null) and (opts.split_override == null) and (df_mode != 0);
    if (use_direct_fused) {
        const pipe_mode = (df_mode == 2) and (@rem(k_dim, 512) == 0);
        const kern_df = try getStage1DirectFusedKernel(pipe_mode);
        const bm_df: c_int = if (pipe_mode) 32 else s1DirectFusedBm();
        const nsg_df: c_int = if (bm_df == 64) 16 else 8;
        const tile_x: bool = if (pipe_mode) true else s1DirectFusedTileX();
        const fast_silu = (parseEnvInt("TNX_MOE_S1_FAST_SILU", 0) != 0);
        const nb_inter = @divExact(inter, 256);
        const sub_n: c_int = @divExact(bm_tile, bm_df);
        const tile_grid: c_int = max_tiles * sub_n;
        const nt_df: c_int = nsg_df * 32;
        const df_key = Stage1DirectFusedCfgKey{
            .total_pairs = total_pairs,
            .max_tiles = max_tiles,
            .inter = inter,
            .k_dim = k_dim,
            .bm_t = bm_df,
            .nsg_t = nsg_df,
            .tile_x = tile_x,
            .fast_silu = fast_silu,
            .pipe_mode = pipe_mode,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const df_cfg = g_stage1_direct_fused_cfgs.get(df_key) orelse blk_df: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const qsh = [_]c_int{ total_pairs, inter };
            const ssh = [_]c_int{ nb_inter, total_pairs };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
            if (tile_x) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid * nt_df, nb_inter, 1));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * nt_df, tile_grid, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_df, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_df));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_tile));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_df));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FAST_SILU", @intFromBool(fast_silu)));
            try g_stage1_direct_fused_cfgs.put(std.heap.c_allocator, df_key, c);
            break :blk_df c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const df_ins = [_]mlx.mlx_array{ xq, w_gu, xs, ws_gu, tiles, tcount, rmap };
        const df_in_vec = mlx.mlx_vector_array_new_data(&df_ins, df_ins.len);
        defer _ = mlx.mlx_vector_array_free(df_in_vec);
        var df_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(df_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&df_out_vec, kern_df, df_in_vec, df_cfg, st));

        var act_q = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act_q);
        var act_s = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act_s);
        try mlx.check(mlx.mlx_vector_array_get(&act_q, df_out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&act_s, df_out_vec, 1));
        return .{ .q = act_q, .s = act_s };
    }
    const use_pre = can_pre and (opts.pre_override orelse (bm_tile == 128 or useS1PreGather(is_mapped, total_pairs)));
    if (use_pre) {
        const e_cnt: c_int = if (mlx.mlx_array_ndim(w_gu) >= 1) mlx.mlx_array_shape(w_gu)[0] else 1;
        const persist_s1 = expertPersistEnabled() and e_cnt >= 1;
        const split_persist = if (opts.split_override) |so|
            (bm_tile >= 64 and so)
        else
            resolveS1Split(bm_tile, total_pairs, persist_s1);
        const s1_split_direct = is_mapped and split_persist and bm_tile == 64 and !persist_s1 and (parseEnvInt("TNX_MOE_S1_SPLIT_DIRECT", 0) != 0);

        var xq_use = xq;
        var xs_use = xs;
        var xq_owned: ?mlx.mlx_array = null;
        var xs_owned: ?mlx.mlx_array = null;
        defer {
            if (xq_owned) |a| _ = mlx.mlx_array_free(a);
            if (xs_owned) |a| _ = mlx.mlx_array_free(a);
        }
        if (is_mapped and !s1_split_direct) {
            const m_rows_xq = mlx.mlx_array_shape(xq)[0];
            const kg = @divExact(k_dim, 256);
            const kg_kern = try getGatherXKernel();
            const gkey = GatherXCfgKey{ .total_pairs = total_pairs, .k_dim = k_dim, .m_rows = m_rows_xq };
            _ = std.c.pthread_mutex_lock(&g_fused_mu);
            const gcfg = g_gather_x_cfgs.get(gkey) orelse blk_g: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                }
                const qsh = [_]c_int{ total_pairs, k_dim };
                const ssh = [_]c_int{ kg, total_pairs };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(total_pairs + 7, 8) * 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KG", kg));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_ROWS", m_rows_xq));
                try g_gather_x_cfgs.put(std.heap.c_allocator, gkey, c);
                break :blk_g c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);

            const gins = [_]mlx.mlx_array{ xq, xs, rmap };
            const gin_vec = mlx.mlx_vector_array_new_data(&gins, gins.len);
            defer _ = mlx.mlx_vector_array_free(gin_vec);
            var gout_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(gout_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&gout_vec, kg_kern, gin_vec, gcfg, st));

            var gx = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(gx);
            var gs = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(gs);
            try mlx.check(mlx.mlx_vector_array_get(&gx, gout_vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&gs, gout_vec, 1));
            xq_owned = gx;
            xs_owned = gs;
            xq_use = gx;
            xs_use = gs;
        }

        const grid_exp: c_int = if (persist_s1) @min(e_cnt, max_tiles) else 0;
        const nb_inter = @divExact(inter, 256);

        if (split_persist) {
            const rq_fast = parseEnvInt("TNX_MOE_RQ_FAST", 0) != 0;
            const k_rq = if (rq_fast) try getRotQuant256FastKernel() else try getRotQuant256Kernel();
            const p_tile_x = (parseEnvInt("TNX_MOE_S1_P_TILEX", 1) != 0);
            const fast_silu = (parseEnvInt("TNX_MOE_S1_FAST_SILU", 0) != 0);
            const sw_dt: mlx.mlx_dtype = if (parseEnvInt("TNX_MOE_S1_SW_BF16", 0) != 0) .bfloat16 else if (parseEnvInt("TNX_MOE_S1_SW_F16", 0) != 0) .float16 else .float32;
            const act_sw = if (s1_split_direct) blk_swd_run: {
                const k_sw_d = try getStage1SplitSwigluDirectKernel();
                const bn_d: c_int = if (parseEnvInt("TNX_MOE_S1_P_BN", 64) == 128) 128 else 64;
                const nsg_d_default: c_int = if (bn_d == 128) 8 else 4;
                const nsg_d_raw = parseEnvInt("TNX_MOE_S1_P_NSG", nsg_d_default);
                const nsg_d: c_int = if (bn_d == 128) 8 else if (nsg_d_raw == 8) 8 else 4;
                const pipe_raw = parseEnvInt("TNX_MOE_S1_DIRECT_PIPE", 0);
                const pipe_t: c_int = if (pipe_raw == 1) 1 else if (pipe_raw == 2) 2 else 0;
                const sw_d_key = Stage1SplitSwigluDirectCfgKey{
                    .total_pairs = total_pairs,
                    .max_tiles = max_tiles,
                    .inter = inter,
                    .k_dim = k_dim,
                    .bm_t = bm_tile,
                    .bn_t = bn_d,
                    .nsg_t = nsg_d,
                    .tile_x = p_tile_x,
                    .fast_silu = fast_silu,
                    .pipe_t = pipe_t,
                    .out_dt = sw_dt,
                };
                _ = std.c.pthread_mutex_lock(&g_fused_mu);
                const c_sw_d = g_stage1_split_sw_direct_cfgs.get(sw_d_key) orelse blk_swd: {
                    const c = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer {
                        _ = mlx.mlx_fast_metal_kernel_config_free(c);
                        _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                    }
                    const sw_sh = [_]c_int{ total_pairs, inter };
                    const n_tiles = @divExact(inter, bn_d);
                    const nt_sw = nsg_d * 32;
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sw_sh, 2, sw_dt));
                    if (p_tile_x) {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, max_tiles * nt_sw, n_tiles, 1));
                    } else {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * nt_sw, max_tiles, 1));
                    }
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_sw, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", sw_dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_tile));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_d));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_d));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(p_tile_x)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FAST_SILU", @intFromBool(fast_silu)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PIPE_T", pipe_t));
                    try g_stage1_split_sw_direct_cfgs.put(std.heap.c_allocator, sw_d_key, c);
                    break :blk_swd c;
                };
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);

                const sw_ins = [_]mlx.mlx_array{ xq, w_gu, xs, ws_gu, tiles, tcount, rmap };
                const sw_in_vec = mlx.mlx_vector_array_new_data(&sw_ins, sw_ins.len);
                defer _ = mlx.mlx_vector_array_free(sw_in_vec);
                var sw_out_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(sw_out_vec);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&sw_out_vec, k_sw_d, sw_in_vec, c_sw_d, st));
                var sw_arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sw_arr);
                try mlx.check(mlx.mlx_vector_array_get(&sw_arr, sw_out_vec, 0));
                break :blk_swd_run sw_arr;
            } else blk_sw25_run: {
                const k_sw = try getStage1SplitSwigluKernel();
                const p_persist = persist_s1 and (parseEnvInt("TNX_MOE_S1_P_PERSIST", 1) != 0);
                const split_min_pairs = parseEnvInt("TNX_MOE_S1_SPLIT_MIN_PAIRS", 32768);
                const split_bm128 = (!p_persist) and (bm_tile == 64) and (parseEnvInt("TNX_MOE_S1_SPLIT_BM128", 0) != 0) and (total_pairs >= split_min_pairs);
                const coal_default: c_int = if (p_persist and bm_tile == 64 and total_pairs >= e_cnt * 64) 1 else 0;
                const p_coalesce = p_persist and (bm_tile == 64) and (parseEnvInt("TNX_MOE_S1_COALESCE", coal_default) != 0);
                const bm_p: c_int = if (p_coalesce or split_bm128) 128 else bm_tile;
                const default_bn_p: c_int = if (split_bm128) 64 else if (bm_p == 128) 128 else if (!p_persist) 128 else if (sdk.system.gpuCoreCount() >= 40) 64 else 128;
                const bn_p_raw = parseEnvInt("TNX_MOE_S1_P_BN", default_bn_p);
                const bn_p: c_int = if (split_bm128) 64 else if (bn_p_raw == 64) 64 else 128;
                const nsg_p_raw = parseEnvInt("TNX_MOE_S1_P_NSG", if ((bm_p == 128 and bn_p == 128) or (bm_p == 64 and bn_p == 128)) 16 else 8);
                const nsg_p: c_int = if (split_bm128) 8 else if (bm_p == 128 and bn_p == 128) 16 else if (nsg_p_raw == 16) 16 else if (nsg_p_raw == 4 and bn_p == 64) 4 else 8;
                const tbatch_raw = parseEnvInt("TNX_MOE_S1_P_TBATCH", 2);
                const s1_pair_raw = parseEnvInt("TNX_MOE_S1_PAIR", -1);
                const s1_p_pair: c_int = if (!p_persist and bm_p == 64 and ((bn_p == 64 and (nsg_p == 4 or nsg_p == 8)) or (bn_p == 128 and nsg_p == 16))) blk_s1p: {
                    if (bn_p == 64 and nsg_p == 4 and s1_pair_raw == 1) break :blk_s1p 2;
                    break :blk_s1p resolvePairFlag("TNX_MOE_S1_PAIR", total_pairs, "TNX_MOE_S1_PAIR_MIN_PAIRS");
                } else 1;
                const t_batch: c_int = if (((p_persist and !p_coalesce and tbatch_raw == 2) or s1_p_pair == 2) and bm_p == 64 and ((bn_p == 64 and (nsg_p == 4 or nsg_p == 8)) or (bn_p == 128 and nsg_p == 16))) 2 else 1;
                const p_overlap = (parseEnvInt("TNX_MOE_S1_P_OVERLAP", 0) != 0);
                const use_pt_p = (!p_persist and (t_batch == 2 or split_bm128));
                const pt_max_p: c_int = if (use_pt_p) @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs)) else max_tiles;
                var pt_p: ?PairTilesOut = if (use_pt_p) try buildPairTiles(tiles, tcount, pt_max_p, st) else null;
                defer if (pt_p) |*pt| pt.deinit();
                const tiles_p = if (pt_p) |pt| pt.tiles else tiles;
                const tcount_p = if (pt_p) |pt| pt.count else tcount;

                const sw_key = Stage1SplitSwigluCfgKey{
                    .total_pairs = total_pairs,
                    .max_tiles = pt_max_p,
                    .inter = inter,
                    .k_dim = k_dim,
                    .bm_t = bm_p,
                    .bn_t = bn_p,
                    .nsg_t = nsg_p,
                    .t_batch = t_batch,
                    .tile_x = p_tile_x,
                    .expert_persist = p_persist,
                    .coalesce_tiles = p_coalesce,
                    .p_overlap = p_overlap,
                    .fast_silu = fast_silu,
                    .grid_exp = if (p_persist) grid_exp else pt_max_p,
                    .out_dt = sw_dt,
                };
                _ = std.c.pthread_mutex_lock(&g_fused_mu);
                const c_sw = g_stage1_split_sw_cfgs.get(sw_key) orelse blk_sw: {
                    const c = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer {
                        _ = mlx.mlx_fast_metal_kernel_config_free(c);
                        _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                    }
                    const sw_sh = [_]c_int{ total_pairs, inter };
                    const n_tiles = @divExact(inter, bn_p);
                    const nt_sw = nsg_p * 32;
                    const y_grid: c_int = if (p_persist) grid_exp else pt_max_p;
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sw_sh, 2, sw_dt));
                    if (p_tile_x) {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, y_grid * nt_sw, n_tiles, 1));
                    } else {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * nt_sw, y_grid, 1));
                    }
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_sw, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", sw_dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_p));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_p));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_p));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "T_BATCH", t_batch));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(p_tile_x)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERT_PERSIST", @intFromBool(p_persist)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COALESCE_TILES", @intFromBool(p_coalesce)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "P_OVERLAP", @intFromBool(p_overlap)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FAST_SILU", @intFromBool(fast_silu)));
                    try g_stage1_split_sw_cfgs.put(std.heap.c_allocator, sw_key, c);
                    break :blk_sw c;
                };
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);

                const sw_ins = [_]mlx.mlx_array{ xq_use, w_gu, xs_use, ws_gu, tiles_p, tcount_p };
                const sw_in_vec = mlx.mlx_vector_array_new_data(&sw_ins, sw_ins.len);
                defer _ = mlx.mlx_vector_array_free(sw_in_vec);
                var sw_out_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(sw_out_vec);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&sw_out_vec, k_sw, sw_in_vec, c_sw, st));
                var sw_arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sw_arr);
                try mlx.check(mlx.mlx_vector_array_get(&sw_arr, sw_out_vec, 0));
                break :blk_sw25_run sw_arr;
            };
            defer _ = mlx.mlx_array_free(act_sw);

            const rq_key = RotQuant256CfgKey{ .total_pairs = total_pairs, .inter = inter, .in_dt = sw_dt, .rq_fast = rq_fast };
            _ = std.c.pthread_mutex_lock(&g_fused_mu);
            const c_rq = g_rot_quant256_cfgs.get(rq_key) orelse blk_rq: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                }
                const qsh = [_]c_int{ total_pairs, inter };
                const ssh = [_]c_int{ nb_inter, total_pairs };
                const rq_grid_x: c_int = if (rq_fast) @divTrunc(total_pairs + 31, 32) * 256 else @divTrunc(total_pairs + 7, 8) * 256;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, rq_grid_x, nb_inter, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IN_T", sw_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
                try g_rot_quant256_cfgs.put(std.heap.c_allocator, rq_key, c);
                break :blk_rq c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);

            const rq_ins = [_]mlx.mlx_array{act_sw};
            const rq_in_vec = mlx.mlx_vector_array_new_data(&rq_ins, rq_ins.len);
            defer _ = mlx.mlx_vector_array_free(rq_in_vec);
            var rq_out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(rq_out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rq_out_vec, k_rq, rq_in_vec, c_rq, st));

            var act_q = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act_q);
            var act_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act_s);
            try mlx.check(mlx.mlx_vector_array_get(&act_q, rq_out_vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&act_s, rq_out_vec, 1));
            return .{ .q = act_q, .s = act_s };
        }

        if (!split_persist and s1ResidentEnabled()) {
            const kern_res = try getStage1ResKernel();
            const res_tiles_raw = parseEnvInt("TNX_MOE_S1_RES_TILES", 4);
            const res_tiles: c_int = @max(@as(c_int, 1), @min(@as(c_int, 16), res_tiles_raw));
            const bm_raw = parseEnvInt("TNX_MOE_S1_RES_BM", 32);
            const bm_t: c_int = if (bm_raw == 64) 64 else 32;
            const bn_raw = parseEnvInt("TNX_MOE_S1_RES_BN", 256);
            const bn_t: c_int = if (bn_raw == 128) 128 else 256;
            const half_reg: bool = parseEnvInt("TNX_MOE_S1_RES_HALFREG", 0) != 0;
            const nsg_default: c_int = if (bm_t == 64 or (!half_reg and bm_t == 32)) 16 else 8;
            const nsg_raw = parseEnvInt("TNX_MOE_S1_RES_NSG", nsg_default);
            const nsg_t: c_int = if (nsg_raw == 8) 8 else 16;
            const cap_t: c_int = @divExact(bm_t * bn_t, nsg_t * 32);
            const batch_default: c_int = if (!half_reg and bm_t == 32 and nsg_t == 16 and cap_t <= 16) 2 else 1;
            const batch_raw = parseEnvInt("TNX_MOE_S1_RES_BATCH", batch_default);
            const batch_t: c_int = if (half_reg)
                1
            else if (batch_raw == 4 and cap_t <= 16)
                4
            else if (batch_raw >= 2 and cap_t <= 32)
                2
            else
                1;
            const ot_default: c_int = if (nsg_t == 16) 16 else 8;
            const ot_raw = parseEnvInt("TNX_MOE_S1_RES_OT_ROWS", ot_default);
            const ot_rows_t: c_int = if (ot_raw == 8) 8 else 16;
            const kg = @divExact(k_dim, 256);
            const max_sgb: c_int = if (half_reg) blk_hr_r: {
                const gate_floats: c_int = if (bm_t == 64 and bn_t == 256) 0 else @divExact(bm_t * bn_t, 2);
                break :blk_hr_r @divTrunc(@as(c_int, 8192) - gate_floats, bm_t + bn_t);
            } else @divTrunc(@as(c_int, 4096), batch_t * bm_t + 2 * bn_t);
            const sgb_default: c_int = @min(kg, @min(@as(c_int, 4), max_sgb));
            const sgb: c_int = @max(@as(c_int, 1), @min(max_sgb, parseEnvInt("TNX_MOE_S1_RES_SGB", sgb_default)));
            const tile_x = parseEnvInt("TNX_MOE_S1_RES_TILEX", 0) != 0;

            const b_chunk: c_int = res_tiles * bm_tile;
            const max_chunks: c_int = @min(max_tiles, @divTrunc(total_pairs + b_chunk - 1, b_chunk) + @min(e_cnt, total_pairs));
            var res_chunks = try buildResChunks(tiles, tcount, max_chunks, res_tiles, st);
            defer res_chunks.deinit();

            const rkey = Stage1ResH8CfgKey{
                .total_pairs = total_pairs,
                .max_chunks = max_chunks,
                .inter = inter,
                .k_dim = k_dim,
                .bm_t = bm_t,
                .bn_t = bn_t,
                .nsg_t = nsg_t,
                .ot_rows_t = ot_rows_t,
                .sgb = sgb,
                .batch_t = batch_t,
                .tile_x = tile_x,
                .half_reg = half_reg,
            };
            _ = std.c.pthread_mutex_lock(&g_fused_mu);
            const rcfg = g_stage1_res_h8_cfgs.get(rkey) orelse blk_r: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                }
                const qsh = [_]c_int{ total_pairs, inter };
                const ssh = [_]c_int{ nb_inter, total_pairs };
                const nt_res: c_int = nsg_t * 32;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
                if (tile_x) {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, max_chunks * nt_res, nb_inter, 1));
                } else {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * nt_res, max_chunks, 1));
                }
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_res, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SG_B_MAX", sgb));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BATCH_T", batch_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HALF_REG", @intFromBool(half_reg)));
                try g_stage1_res_h8_cfgs.put(std.heap.c_allocator, rkey, c);
                break :blk_r c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);

            const rins = [_]mlx.mlx_array{ xq_use, w_gu, xs_use, ws_gu, res_chunks.tiles, res_chunks.count };
            const rin_vec = mlx.mlx_vector_array_new_data(&rins, rins.len);
            defer _ = mlx.mlx_vector_array_free(rin_vec);
            var rout_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(rout_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rout_vec, kern_res, rin_vec, rcfg, st));

            var act_q = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act_q);
            var act_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act_s);
            try mlx.check(mlx.mlx_vector_array_get(&act_q, rout_vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&act_s, rout_vec, 1));
            return .{ .q = act_q, .s = act_s };
        }

        if (!split_persist and !persist_s1 and s1FastEnabled() and bm_tile <= 64) {
            const kern_fast = try getStage1FastKernel();
            const bm_raw = parseEnvInt("TNX_MOE_S1_FAST_BM", if (bm_tile >= 64) 64 else 32);
            const bm_sub: c_int = if (bm_raw == 32) 32 else if (bm_tile >= 64) 64 else 32;
            const bn_t: c_int = if (parseEnvInt("TNX_MOE_S1_FAST_BN", 128) == 256) 256 else 128;
            const nsg_default: c_int = if (bm_sub == 64 and bn_t == 128) 16 else 8;
            const nsg_raw = parseEnvInt("TNX_MOE_S1_FAST_NSG", nsg_default);
            const nsg_t: c_int = if (nsg_raw == 16) 16 else if (nsg_raw == 4 and bm_sub == 32 and bn_t == 128) 4 else 8;
            const ot_default: c_int = if (bm_sub >= 64 or bn_t == 256) 16 else 8;
            const ot_raw = parseEnvInt("TNX_MOE_S1_FAST_OT_ROWS", ot_default);
            const ot_rows_t: c_int = if (ot_raw == 8) 8 else 16;
            const half_reg: bool = parseEnvInt("TNX_MOE_S1_FAST_HALFREG", 1) != 0;
            const kg = @divExact(k_dim, 256);
            const max_sgb: c_int = if (half_reg) blk_hr_f: {
                const gate_floats: c_int = if (bm_sub == 64 and bn_t == 256) 0 else @divExact(bm_sub * bn_t, 2);
                break :blk_hr_f @divTrunc(@as(c_int, 8192) - gate_floats, bm_sub + bn_t);
            } else @divTrunc(@as(c_int, 4096), bm_sub + 2 * bn_t);
            const sgb_default: c_int = if (half_reg and bm_sub == 32 and bn_t == 128)
                @min(kg, @min(@as(c_int, 8), max_sgb))
            else
                @min(kg, @min(@as(c_int, 4), max_sgb));
            const sgb: c_int = @max(@as(c_int, 1), @min(max_sgb, parseEnvInt("TNX_MOE_S1_FAST_SGB", sgb_default)));
            const tile_x = parseEnvInt("TNX_MOE_S1_FAST_TILEX", 0) != 0;
            const fkey = Stage1FastH8CfgKey{
                .total_pairs = total_pairs,
                .max_tiles = max_tiles,
                .inter = inter,
                .k_dim = k_dim,
                .bm_sub = bm_sub,
                .bm_in = bm_tile,
                .bn_t = bn_t,
                .nsg_t = nsg_t,
                .ot_rows_t = ot_rows_t,
                .sgb = sgb,
                .tile_x = tile_x,
                .half_reg = half_reg,
            };
            _ = std.c.pthread_mutex_lock(&g_fused_mu);
            const fcfg = g_stage1_fast_h8_cfgs.get(fkey) orelse blk_f: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                }
                const qsh = [_]c_int{ total_pairs, inter };
                const ssh = [_]c_int{ nb_inter, total_pairs };
                const nt_s1: c_int = nsg_t * 32;
                const sub_n_s1: c_int = @divExact(bm_tile, bm_sub);
                const tile_grid: c_int = max_tiles * sub_n_s1;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
                if (tile_x) {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid * nt_s1, nb_inter, 1));
                } else {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * nt_s1, tile_grid, 1));
                }
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s1, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_SUB", bm_sub));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_tile));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SG_B_MAX", sgb));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HALF_REG", @intFromBool(half_reg)));
                try g_stage1_fast_h8_cfgs.put(std.heap.c_allocator, fkey, c);
                break :blk_f c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);

            const fins = [_]mlx.mlx_array{ xq_use, w_gu, xs_use, ws_gu, tiles, tcount };
            const fin_vec = mlx.mlx_vector_array_new_data(&fins, fins.len);
            defer _ = mlx.mlx_vector_array_free(fin_vec);
            var fout_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(fout_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&fout_vec, kern_fast, fin_vec, fcfg, st));

            var act_q = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act_q);
            var act_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(act_s);
            try mlx.check(mlx.mlx_vector_array_get(&act_q, fout_vec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&act_s, fout_vec, 1));
            return .{ .q = act_q, .s = act_s };
        }

        const kern_pre = try getStage1PreKernel();
        const s1_pair: c_int = if (bm_tile == 64 and !persist_s1) resolvePairFlag("TNX_MOE_S1_PAIR", total_pairs, "TNX_MOE_S1_PAIR_MIN_PAIRS") else 1;
        const bm_sub: c_int = if (bm_tile == 128) 128 else if (bm_tile == 32) 32 else if (s1_pair == 2) 64 else blk_bm: {
            const bm_sub_raw = parseEnvInt("TNX_MOE_S1_BM", bm_tile);
            break :blk_bm if (bm_sub_raw == 32) 32 else 64;
        };
        const bn_t: c_int = if (bm_sub == 128) 128 else blk_bn: {
            const bn_raw = parseEnvInt("TNX_MOE_S1_BN", 256);
            break :blk_bn if (bn_raw == 128) 128 else 256;
        };
        const nsg_default: c_int = if (bm_sub == 128 or (bm_sub == 64 and bn_t == 256)) 16 else 8;
        const nsg_raw = parseEnvInt("TNX_MOE_S1_NSG", nsg_default);
        const nsg_t: c_int = if (bm_sub == 128) 16 else if (nsg_raw == 16) 16 else 8;
        const ot_raw = parseEnvInt("TNX_MOE_S1_OT_ROWS", 16);
        const ot_rows_t: c_int = if (ot_raw == 8) 8 else 16;
        const half_reg_env = parseEnvInt("TNX_MOE_S1_HALFREG", 0) != 0;
        const half_reg: bool = half_reg_env and (s1_pair == 1) and (bm_sub <= 64);
        const max_sgb: c_int = if (half_reg) blk_hr_sgb: {
            const gate_floats: c_int = if (bm_sub == 64 and bn_t == 256) 0 else @divExact(bm_sub * bn_t, 2);
            break :blk_hr_sgb @divTrunc(@as(c_int, 8192) - gate_floats, bm_sub + bn_t);
        } else @divTrunc(@as(c_int, 4096), s1_pair * bm_sub + 2 * bn_t);
        const sgb_default: c_int = if (half_reg)
            @min(@divExact(k_dim, 256), max_sgb)
        else if (!persist_s1 and (bm_sub == 128 or (s1_pair == 2 and bn_t == 128)))
            8
        else
            4;
        const sgb_raw = parseEnvInt("TNX_MOE_S1_SGB", sgb_default);
        const sgb: c_int = @max(@as(c_int, 1), @min(max_sgb, sgb_raw));
        const tile_x_env = parseEnvInt("TNX_MOE_S1_TILEX", -1);
        const tile_x = if (tile_x_env == 0) false else if (tile_x_env == 1) true else (s1_pair == 2);
        const pt_max_s1: c_int = if (s1_pair == 2) @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs)) else max_tiles;
        var pt_s1: ?PairTilesOut = if (s1_pair == 2) try buildPairTiles(tiles, tcount, pt_max_s1, st) else null;
        defer if (pt_s1) |*pt| pt.deinit();
        const tiles_s1 = if (pt_s1) |pt| pt.tiles else tiles;
        const tcount_s1 = if (pt_s1) |pt| pt.count else tcount;
        const pkey = Stage1PreH8CfgKey{
            .total_pairs = total_pairs,
            .max_tiles = pt_max_s1,
            .inter = inter,
            .k_dim = k_dim,
            .bm_sub = bm_sub,
            .bm_in = bm_tile,
            .bn_t = bn_t,
            .nsg_t = nsg_t,
            .ot_rows_t = ot_rows_t,
            .sgb = sgb,
            .tile_x = tile_x,
            .expert_persist = persist_s1,
            .tile_pair = s1_pair,
            .grid_exp = grid_exp,
            .half_reg = half_reg,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const pcfg = g_stage1_pre_h8_cfgs.get(pkey) orelse blk_p: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const qsh = [_]c_int{ total_pairs, inter };
            const ssh = [_]c_int{ nb_inter, total_pairs };
            const nt_s1: c_int = nsg_t * 32;
            const sub_n_s1: c_int = @divExact(bm_tile, bm_sub);
            const tile_grid: c_int = if (persist_s1) grid_exp else if (s1_pair == 2) pt_max_s1 else max_tiles * sub_n_s1;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
            if (tile_x) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid * nt_s1, nb_inter, 1));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * nt_s1, tile_grid, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s1, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_SUB", bm_sub));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_tile));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SG_B_MAX", sgb));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERT_PERSIST", @intFromBool(persist_s1)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", s1_pair));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HALF_REG", @intFromBool(half_reg)));
            try g_stage1_pre_h8_cfgs.put(std.heap.c_allocator, pkey, c);
            break :blk_p c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const pins = [_]mlx.mlx_array{ xq_use, w_gu, xs_use, ws_gu, tiles_s1, tcount_s1 };
        const pin_vec = mlx.mlx_vector_array_new_data(&pins, pins.len);
        defer _ = mlx.mlx_vector_array_free(pin_vec);
        var pout_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(pout_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&pout_vec, kern_pre, pin_vec, pcfg, st));

        var act_q = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act_q);
        var act_s = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act_s);
        try mlx.check(mlx.mlx_vector_array_get(&act_q, pout_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&act_s, pout_vec, 1));
        return .{ .q = act_q, .s = act_s };
    }

    const kern = try getStage1CoopKernel();
    const key = Stage1CoopH8CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .inter = inter, .k_dim = k_dim, .is_mapped = is_mapped };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage1_coop_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        const nb_inter = @divExact(inter, 256);
        const tile_x = nb_inter > 2;
        const ssh = [_]c_int{ nb_inter, total_pairs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        if (tile_x) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, max_tiles * 256, nb_inter, 1));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 256, max_tiles, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
        try g_stage1_coop_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_gu, xs, ws_gu, tiles, tcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Fused standalone SwiGLU (`y1 [total_pairs, 2 * inter]`) + `splitmix64` sign + FWHT(`fmt_i.h`) +
/// symmetric int8 quantization (`F`), emitting `(act_q [total_pairs, inter] int8, act_s)` in one TG pass.
pub fn swigluQuantHint8(
    y1: mlx.mlx_array,
    fmt_i: bf64.Format,
    st: mlx.mlx_stream,
) !QuantI8 {
    const sh = mlx.getShape(y1);
    if (sh.len != 2 or sh[0] < 1 or sh[1] < 64 or @rem(sh[1], 2) != 0) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(y1);
    if (in_dt != .bfloat16 and in_dt != .float16 and in_dt != .float32) return error.TurboNaxBadShape;
    const total_pairs = sh[0];
    const inter = @divExact(sh[1], 2);
    if (fmt_i.invalid(@intCast(inter)) != null) return error.TurboNaxBadShape;
    const b_blk: c_int = if (fmt_i.scale == .row) 0 else @intCast(fmt_i.b);

    const h_val: c_int = @intCast(fmt_i.h);
    const invb_bits: u32 = if (fmt_i.h == 0) 0 else @bitCast(bf64.invSqrt(fmt_i.h));
    const swq_fast_env = if (std.c.getenv("TNX_MOE_SWQ_FAST")) |raw| std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1") else false;
    const swq_fast = swq_fast_env and (h_val == 256) and (b_blk == 256) and (@rem(inter, 512) == 0) and (in_dt == .bfloat16 or in_dt == .float16);
    const swq_rps: c_int = if (swq_fast) blk_rps: {
        const rps_default: c_int = if (total_pairs >= 1024) 4 else if (total_pairs >= 256) 2 else 1;
        const rps_raw = parseEnvInt("TNX_MOE_SWQ_RPS", rps_default);
        break :blk_rps if (rps_raw == 1 or rps_raw == 2 or rps_raw == 4 or rps_raw == 8) rps_raw else rps_default;
    } else 1;
    const swq_4row = (!swq_fast) and (parseEnvInt("TNX_MOE_SWQ_4ROW", 0) != 0) and (h_val == 256) and (b_blk == 256) and (@rem(inter, 512) == 0);
    const kern = try getSwigluQuantKernel();
    const key = SwigluQuantCfgKey{ .total_pairs = total_pairs, .inter = inter, .h = h_val, .b_blk = b_blk, .invb_bits = invb_bits, .in_dt = in_dt, .swq_4row = swq_4row, .swq_fast = swq_fast, .swq_rps = swq_rps };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_swq_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        if (b_blk == 0) {
            const ssh_row = [_]c_int{total_pairs};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh_row, 1, .float32));
        } else {
            const nb = @divExact(inter, b_blk);
            const ssh_blk = [_]c_int{ nb, total_pairs };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh_blk, 2, .float32));
        }
        const swq_grid_x: c_int = if (swq_fast) blk_gx: {
            const rows_per_tg = 4 * swq_rps;
            break :blk_gx @divTrunc(total_pairs + rows_per_tg - 1, rows_per_tg) * 256;
        } else if (swq_4row)
            @divTrunc(total_pairs + 3, 4) * 256
        else
            total_pairs * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, swq_grid_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IN_T", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H", h_val));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "B", b_blk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INVB", @bitCast(invb_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SWQ_4ROW", @intFromBool(swq_4row)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SWQ_FAST", @intFromBool(swq_fast)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SWQ_RPS", swq_rps));
        try g_swq_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{y1};
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Fused Stage-2 cooperative NAX GEMM (`BM=64, BN=128`, `I8-H256-B256F`) + weighted scatter-reduce
/// directly into `[m_rows, k_dim]` (`out_dt`) via `atomic_fetch_add_explicit` on zero-initialized `f32`.
/// Eliminates post-Stage-2 `argsort(order)`, `take_axis`, `multiply`, and `sum_axis`.
pub fn coopGemmStage2ScatterB256(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, total_pairs, max_tiles, k_dim, inter, m_rows, topk, out_dt, 64, st);
}

const Stage2Opts = struct {
    force_bm_s2: ?c_int = null,
    force_pair_n: ?c_int = null,
    det5_defer_out: ?*Det5Deferred = null,
};

/// Fused Stage-2 cooperative NAX GEMM + compact-log deterministic table build (`MODE 2` + `MODE 46`),
/// deferring `MODE 45` finalization to `hcNormWriteDownSiluQuantRfPrefillDet5Fused`.
pub fn coopGemmStage2Det5DeferredB256Bm(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !Det5Deferred {
    var out: Det5Deferred = .{};
    errdefer out.deinit();
    const dummy = try coopGemmStage2ScatterB256BmImpl(
        act_q,
        w_dn,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        null,
        null,
        total_pairs,
        max_tiles,
        k_dim,
        inter,
        m_rows,
        topk,
        .bfloat16,
        bm_tile,
        .{ .det5_defer_out = &out },
        st,
    );
    if (dummy.ctx != null) _ = mlx.mlx_array_free(dummy);
    return out;
}

/// Fused Stage-2 cooperative NAX GEMM + weighted scatter-reduce with explicit tile height `bm_tile` (`32`, `64`, or `128`).
pub fn coopGemmStage2ScatterB256Bm(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return coopGemmStage2ScatterB256BmImpl(act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, null, null, total_pairs, max_tiles, k_dim, inter, m_rows, topk, out_dt, bm_tile, .{}, st);
}

/// Fused Stage-2 cooperative NAX GEMM + weighted scatter-reduce + shared-expert gated add -> `out_dt`.
pub fn coopGemmStage2ScatterB256BmWithShared(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return coopGemmStage2ScatterB256BmImpl(act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores, shared_down, gate_logit, total_pairs, max_tiles, k_dim, inter, m_rows, topk, out_dt, bm_tile, .{}, st);
}

fn coopGemmStage2ScatterB256BmImpl(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    bm_tile: c_int,
    opts: Stage2Opts,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or k_dim < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (bm_tile != 32 and bm_tile != 64 and bm_tile != 128) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    const with_shared = shared_down_opt != null and gate_opt != null;
    var sh_dt: mlx.mlx_dtype = .bfloat16;
    if (with_shared) {
        if (k_dim < 4 or @rem(k_dim, 4) != 0) return error.TurboNaxBadShape;
        sh_dt = mlx.mlx_array_dtype(shared_down_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
    }

    const e_cnt: c_int = if (mlx.mlx_array_ndim(w_dn) >= 1) mlx.mlx_array_shape(w_dn)[0] else 1;
    const persist_s2 = expertPersistEnabled() and e_cnt >= 1;
    const s2_coalesce = persist_s2 and (bm_tile == 64) and (parseEnvInt("TNX_MOE_S2_COALESCE", 0) != 0);
    const s2_bm_env = parseEnvInt("TNX_MOE_S2_BM", -1);
    const s2_bm_min_pairs = parseEnvInt("TNX_MOE_S2_BM_MIN_PAIRS", 0);
    const s2_direct = s2DirectScatterEnabled();
    const bm_s2: c_int = if (opts.force_bm_s2) |fbm|
        fbm
    else if (s2_coalesce)
        128
    else if (!persist_s2) blk_s2bm: {
        if (s2_bm_env == 32) break :blk_s2bm 32;
        if (s2_bm_env == 64 and bm_tile >= 64) break :blk_s2bm if (s2_bm_min_pairs > 0 and total_pairs < s2_bm_min_pairs) 32 else 64;
        if (s2_bm_env == 128 and bm_tile >= 64) break :blk_s2bm if (s2_bm_min_pairs > 0 and total_pairs < s2_bm_min_pairs) 32 else 128;
        break :blk_s2bm bm_tile;
    } else bm_tile;

    const det_i32_raw = parseEnvInt("TNX_MOE_S2_DET_I32", 0);
    const det_i32_mode = det_i32_raw != 0;
    const det_i32_det5 = det_i32_raw == 5;
    const det_i32_sparse = det_i32_raw == 4;
    const det_i32_dual = det_i32_raw == 2;
    const det_mode_u8: u8 = if (det_i32_det5) 5 else if (det_i32_sparse) 4 else if (det_i32_dual) 2 else if (det_i32_mode) 1 else 0;
    if (opts.det5_defer_out != null and det_mode_u8 != 5) return error.TurboNaxBadShape;
    const slot_scatter_mode = !det_i32_mode and (parseEnvInt("TNX_MOE_S2_SLOT_SCATTER", 0) == 1);
    const use_slot_scatter = slot_scatter_mode and (m_rows * topk == total_pairs) and (topk >= 1) and (k_dim >= 4) and (@rem(k_dim, 4) == 0);
    const no_atomic_explicit = s2NoAtomicExplicit();
    const allow_no_atomic = if (det_i32_mode or use_slot_scatter) false else if (no_atomic_explicit) |ev| ev else (useS2NoAtomic(m_rows, total_pairs, topk, k_dim) and !s2_direct and bm_s2 == bm_tile);
    const s2_sorted_bm_ok = if (no_atomic_explicit == true) true else (bm_s2 == bm_tile);
    // Explicit zero-atomic Stage-2 (TNX_MOE_S2_DET_I32=1/2/4/5, TNX_MOE_S2_SLOT_SCATTER=1, TNX_MOE_S2_NO_ATOMIC=1, or TNX_MOE_S2_SORTED=1)
    // never falls back to the float-atomic scatter: a call it cannot take is refused.
    const det_valid = (det_i32_raw == 1 or det_i32_raw == 2 or det_i32_raw == 4 or det_i32_raw == 5) and (m_rows * topk == total_pairs) and (topk >= 1) and ((det_i32_raw == 1 and topk <= 8) or ((det_i32_raw == 2 or det_i32_raw == 4 or det_i32_raw == 5) and topk <= 15)) and (k_dim >= 4) and (@rem(k_dim, 4) == 0) and (inter >= 256) and (@rem(inter, 256) == 0) and (!(det_i32_sparse or det_i32_det5) or @as(i64, m_rows) * @as(i64, k_dim) <= 0x7FFFFFFE);
    if (det_i32_mode and !det_valid) {
        std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: invalid TNX_MOE_S2_DET_I32={d} config (M {d}, topk {d}, pairs {d}, K {d}, inter {d})\n", .{ det_i32_raw, m_rows, topk, total_pairs, k_dim, inter });
        return error.TurboNaxSlotScatterRefused;
    }
    if (slot_scatter_mode and !(m_rows * topk == total_pairs and topk >= 1 and k_dim >= 4 and @rem(k_dim, 4) == 0 and inter >= 256 and @rem(inter, 256) == 0)) {
        std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: deterministic scatter needs M x topk == total_pairs, K % 4 == 0, inter % 256 == 0 (M {d}, topk {d}, pairs {d}, K {d}, inter {d})\n", .{ m_rows, topk, total_pairs, k_dim, inter });
        return error.TurboNaxSlotScatterRefused;
    }
    if (!det_i32_mode and no_atomic_explicit == true and !(m_rows * topk == total_pairs and topk >= 1 and k_dim >= 4 and @rem(k_dim, 4) == 0)) {
        std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: deterministic scatter needs M x topk == total_pairs and K a multiple of 4 (M {d}, topk {d}, pairs {d}, K {d})\n", .{ m_rows, topk, total_pairs, k_dim });
        return error.TurboNaxSortedScatterRefused;
    }
    if (!det_i32_mode and !use_slot_scatter and allow_no_atomic and m_rows * topk == total_pairs and topk >= 1 and k_dim >= 4 and @rem(k_dim, 4) == 0 and s2_sorted_bm_ok) {
        const k_s2 = try getStage2SortedKernel();
        const k_inv = try getInvOrdKernel();
        const k_red = if (with_shared) try getScatterRedSharedKernel() else try getScatterRedKernel();

        const s2_bn_raw = parseEnvInt("TNX_MOE_S2_NO_ATOMIC_BN", parseEnvInt("TNX_MOE_S2_BN", 128));
        const s2_bn: c_int = if (s2_bn_raw == 256 and bm_tile == 64 and @rem(k_dim, 256) == 0) 256 else if (s2_bn_raw == 64) 64 else 128;
        const s2_nsg_raw = parseEnvInt("TNX_MOE_S2_NSG", if ((bm_tile == 128 and s2_bn == 128) or s2_bn == 256) 16 else 8);
        const s2_nsg: c_int = if ((bm_tile == 128 and s2_bn == 128) or s2_bn == 256) 16 else if (s2_nsg_raw == 16 and s2_bn == 128) 16 else if (s2_nsg_raw == 4) 4 else 8;
        const s2_tilex = parseEnvInt("TNX_MOE_S2_NO_ATOMIC_TILEX", 1) != 0;

        const red_vec_default: c_int = if (out_dt != .float32 and @rem(k_dim, 16) == 0) 16 else if (out_dt != .float32 and @rem(k_dim, 8) == 0) 8 else 4;
        const red_vec_raw = parseEnvInt("TNX_MOE_RED_VEC", red_vec_default);
        const red_vec: c_int = if (red_vec_raw == 16 and out_dt != .float32 and @rem(k_dim, 16) == 0) 16 else if (red_vec_raw == 8 and out_dt != .float32 and @rem(k_dim, 8) == 0) 8 else 4;
        const red_tg_raw = parseEnvInt("TNX_MOE_RED_TG", 64);
        const red_tg: c_int = if (red_tg_raw == 32) 32 else if (red_tg_raw == 64) 64 else if (red_tg_raw == 256) 256 else 128;

        const s2_key = Stage2SortedH8CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .k_dim = k_dim, .inter = inter, .out_dt = out_dt, .bm_t = bm_tile, .bn_t = s2_bn, .nsg_t = s2_nsg, .tile_x = s2_tilex };
        const inv_key = InvOrdCfgKey{ .total_pairs = total_pairs, .ord_dt = ord_dt };
        const red_key = ScatterRedH8CfgKey{ .m_rows = m_rows, .k_dim = k_dim, .topk = topk, .sc_dt = sc_dt, .sh_dt = sh_dt, .out_dt = out_dt, .tg_t = red_tg, .vec_w = red_vec, .with_shared = with_shared };

        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const c_s2 = g_stage2_sorted_h8_cfgs.get(s2_key) orelse blk_s2: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const osh = [_]c_int{ total_pairs, k_dim };
            const n_blocks = @divTrunc(k_dim + s2_bn - 1, s2_bn);
            const nt_s2 = s2_nsg * 32;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
            if (s2_tilex) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, max_tiles * nt_s2, n_blocks, 1));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, max_tiles, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s2, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_tile));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", s2_bn));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", s2_nsg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(s2_tilex)));
            try g_stage2_sorted_h8_cfgs.put(std.heap.c_allocator, s2_key, c);
            break :blk_s2 c;
        };
        const c_inv = g_inv_ord_cfgs.get(inv_key) orelse blk_inv: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const ish = [_]c_int{total_pairs};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ish, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divTrunc(total_pairs + 255, 256) * 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try g_inv_ord_cfgs.put(std.heap.c_allocator, inv_key, c);
            break :blk_inv c;
        };
        const c_red = g_scatter_red_h8_cfgs.get(red_key) orelse blk_red: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const rsh = [_]c_int{ m_rows, k_dim };
            const cols_per_tg = red_tg * red_vec;
            const n_x = @divTrunc(k_dim + cols_per_tg - 1, cols_per_tg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &rsh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_x * red_tg, m_rows, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, red_tg, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
            if (with_shared) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SH_T", sh_dt));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TG_T", red_tg));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VEC_W", red_vec));
            try g_scatter_red_h8_cfgs.put(std.heap.c_allocator, red_key, c);
            break :blk_red c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const s2_ins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles, tcount };
        const s2_in_vec = mlx.mlx_vector_array_new_data(&s2_ins, s2_ins.len);
        defer _ = mlx.mlx_vector_array_free(s2_in_vec);
        var s2_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(s2_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&s2_out_vec, k_s2, s2_in_vec, c_s2, st));
        var y_sorted = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&y_sorted, s2_out_vec, 0));
        defer _ = mlx.mlx_array_free(y_sorted);

        const inv_ins = [_]mlx.mlx_array{order};
        const inv_in_vec = mlx.mlx_vector_array_new_data(&inv_ins, inv_ins.len);
        defer _ = mlx.mlx_vector_array_free(inv_in_vec);
        var inv_out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(inv_out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&inv_out_vec, k_inv, inv_in_vec, c_inv, st));
        var inv_ord = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&inv_ord, inv_out_vec, 0));
        defer _ = mlx.mlx_array_free(inv_ord);

        var y_out = mlx.mlx_array_new();
        if (with_shared) {
            var gate_1d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_1d);
            const gsh = mlx.getShape(gate_opt.?);
            if (gsh.len == 1 and gsh[0] == m_rows) {
                try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
            } else {
                try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, st));
            }
            const red_ins = [_]mlx.mlx_array{ y_sorted, inv_ord, scores, shared_down_opt.?, gate_1d };
            const red_in_vec = mlx.mlx_vector_array_new_data(&red_ins, red_ins.len);
            defer _ = mlx.mlx_vector_array_free(red_in_vec);
            var red_out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(red_out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&red_out_vec, k_red, red_in_vec, c_red, st));
            try mlx.check(mlx.mlx_vector_array_get(&y_out, red_out_vec, 0));
        } else {
            const red_ins = [_]mlx.mlx_array{ y_sorted, inv_ord, scores };
            const red_in_vec = mlx.mlx_vector_array_new_data(&red_ins, red_ins.len);
            defer _ = mlx.mlx_vector_array_free(red_in_vec);
            var red_out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(red_out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&red_out_vec, k_red, red_in_vec, c_red, st));
            try mlx.check(mlx.mlx_vector_array_get(&y_out, red_out_vec, 0));
        }
        return y_out;
    }

    var y_f32: mlx.mlx_array = .{ .ctx = null };
    if (!use_slot_scatter and !persist_s2 and !s2_direct and s2FastEnabled() and bm_tile <= 64 and inter <= 4096) {
        const kern_fast = if (det_i32_mode) try getStage2FastDetI32Kernel(det_mode_u8) else try getStage2FastKernel();
        const s2_fast_bm128_req = parseEnvInt("TNX_MOE_S2_FAST_BM128", 0) != 0;
        const use_fast_bm128 = if (opts.force_bm_s2) |fbm|
            (fbm == 128 and bm_tile == 64)
        else
            (s2_fast_bm128_req and (bm_tile == 64) and (s2_bm_min_pairs <= 0 or total_pairs >= s2_bm_min_pairs));
        const bm_raw = parseEnvInt("TNX_MOE_S2_FAST_BM", if (bm_tile >= 64) 64 else 32);
        const bm_fast: c_int = if (opts.force_bm_s2) |fbm|
            fbm
        else if (use_fast_bm128)
            128
        else if (bm_raw == 32)
            32
        else if (bm_tile >= 64)
            64
        else
            32;
        const bm_in_fast: c_int = if (use_fast_bm128) 128 else bm_tile;
        const bn_fast: c_int = if (bm_fast == 128) 64 else if (parseEnvInt("TNX_MOE_S2_FAST_BN", 64) == 128) 128 else 64;
        const nsg_default: c_int = if (bm_fast == 128) 8 else if (bn_fast == 64) 4 else 8;
        const nsg_raw = parseEnvInt("TNX_MOE_S2_FAST_NSG", nsg_default);
        const nsg_fast: c_int = if (bm_fast == 128) 8 else if (nsg_raw == 16 and bm_fast == 64 and bn_fast == 128) 16 else if (nsg_raw == 4 and (bn_fast == 64 or bm_fast == 32)) 4 else 8;
        const ot_default: c_int = if (bm_fast == 128 or bn_fast == 64) 32 else 16;
        const ot_raw = parseEnvInt("TNX_MOE_S2_FAST_OT_ROWS", ot_default);
        const ot_fast: c_int = if (bm_fast == 128) 32 else if (ot_raw == 32 and bn_fast == 64) 32 else 16;
        const tile_x_fast = parseEnvInt("TNX_MOE_S2_FAST_TILEX", 0) != 0;
        const kg = @divExact(inter, 256);
        const sc_smem = if (bm_fast == 128 or kg != 2) true else (parseEnvInt("TNX_MOE_S2_FAST_SC_SMEM", 0) != 0);
        const pt_max_fast: c_int = if (use_fast_bm128) @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs)) else max_tiles;
        var pt_fast: ?PairTilesOut = if (use_fast_bm128) try buildPairTiles(tiles, tcount, pt_max_fast, st) else null;
        defer if (pt_fast) |*pt| pt.deinit();
        const tiles_fast = if (pt_fast) |pt| pt.tiles else tiles;
        const tcount_fast = if (pt_fast) |pt| pt.count else tcount;
        const fkey = Stage2FastH8CfgKey{
            .m_rows = m_rows,
            .max_tiles = pt_max_fast,
            .k_dim = k_dim,
            .inter = inter,
            .topk = topk,
            .sc_dt = sc_dt,
            .ord_dt = ord_dt,
            .bm_t = bm_fast,
            .bm_in = bm_in_fast,
            .bn_t = bn_fast,
            .nsg_t = nsg_fast,
            .ot_rows_t = ot_fast,
            .tile_x = tile_x_fast,
            .sc_smem = sc_smem,
            .det_i32_mode = det_mode_u8,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const fcfg = g_stage2_fast_h8_cfgs.get(fkey) orelse blk_f: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            if (det_i32_mode) {
                try addDetI32Outputs(c, m_rows, k_dim, det_mode_u8);
            } else {
                const osh = [_]c_int{ m_rows, k_dim };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .float32));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
            }
            const n_blocks = @divTrunc(k_dim + bn_fast - 1, bn_fast);
            const nt_s2: c_int = nsg_fast * 32;
            const tile_grid_s2: c_int = if (use_fast_bm128) pt_max_fast else max_tiles * @divExact(bm_tile, bm_fast);
            if (tile_x_fast) {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid_s2 * nt_s2, n_blocks, 1));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, tile_grid_s2, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s2, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ORD_T", ord_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_fast));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_in_fast));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_fast));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_fast));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_fast));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x_fast)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SC_SMEM_T", @intFromBool(sc_smem)));
            try g_stage2_fast_h8_cfgs.put(std.heap.c_allocator, fkey, c);
            break :blk_f c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const fins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles_fast, tcount_fast, order, scores };
        const fin_vec = mlx.mlx_vector_array_new_data(&fins, fins.len);
        defer _ = mlx.mlx_vector_array_free(fin_vec);
        var fout_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(fout_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&fout_vec, kern_fast, fin_vec, fcfg, st));
        if (det_i32_mode) {
            return try dispatchDetI32Finalize(fout_vec, shared_down_opt, gate_opt, m_rows, k_dim, det_mode_u8, out_dt, st);
        }
        y_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&y_f32, fout_vec, 0));
    } else {
        const kern = if (det_i32_mode) try getStage2DetI32Kernel(det_mode_u8) else if (use_slot_scatter) try getStage2SlotScatterKernel() else try getStage2ScatterKernel();
        const grid_exp: c_int = if (persist_s2) @min(e_cnt, max_tiles) else 0;
        const s2_pair: c_int = if (opts.force_pair_n) |fpn|
            (if (fpn == 2) 2 else 1)
        else if (bm_tile == 64 and !persist_s2 and bm_s2 == 64)
            resolvePairFlag("TNX_MOE_S2_PAIR", total_pairs, "TNX_MOE_S2_PAIR_MIN_PAIRS")
        else
            1;
        const use_ptiles_s2 = !persist_s2 and (s2_pair == 2 or (bm_s2 == 128 and bm_tile == 64));
        const bm_in: c_int = if (s2_coalesce) 64 else if (use_ptiles_s2 and bm_s2 == 128) 128 else bm_tile;
        const s2_bn_raw = parseEnvInt("TNX_MOE_S2_BN", 128);
        const bn_t: c_int = if (s2_bn_raw == 64) 64 else if (s2_bn_raw == 256 and bm_s2 == 64) 256 else 128;
        const nsg_s2_raw = parseEnvInt("TNX_MOE_S2_NSG", if ((bm_s2 == 128 and bn_t == 128) or bn_t == 256) 16 else 8);
        const nsg_t: c_int = if ((bm_s2 == 128 and bn_t == 128) or bn_t == 256) 16 else if (nsg_s2_raw == 16 and bn_t == 128 and bm_s2 >= 64) 16 else if (nsg_s2_raw == 4 and (bn_t == 64 or (bm_s2 <= 64 and bn_t == 128))) 4 else 8;
        const ot_default: c_int = if (!persist_s2 and (bn_t == 64 or bn_t == 128)) 16 else if (bn_t == 64 or (bm_s2 == 128 and bn_t == 128)) 16 else 8;
        const ot_raw = parseEnvInt("TNX_MOE_S2_OT_ROWS", ot_default);
        const ot_rows_t: c_int = if (ot_raw == 64 and bm_s2 == 64 and (bn_t == 64 or bn_t == 128))
            64
        else if ((ot_raw == 32 or (ot_raw == 64 and bm_s2 == 32)) and (bn_t == 64 or bn_t == 128))
            32
        else if ((ot_raw == 16 or (ot_raw == 64 and bm_s2 == 128)) and (nsg_t == 16 or bn_t == 64 or bn_t == 128))
            16
        else
            8;
        const ot_f16_raw = parseEnvInt("TNX_MOE_S2_OT_F16", if (det_i32_mode or use_slot_scatter) 0 else -1);
        const ot_f16: bool = if (det_i32_mode or use_slot_scatter) blk_otf16: {
            if (ot_f16_raw != 0 and ot_f16_raw != 1) {
                std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: invalid TNX_MOE_S2_OT_F16={d} (expected 0 or 1)\n", .{ot_f16_raw});
                return error.TurboNaxSlotScatterRefused;
            }
            if (!s2_direct and ot_f16_raw == 0 and ot_rows_t == 64 and bn_t == 128) {
                std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: f32 OT (TNX_MOE_S2_OT_F16=0) cannot run with OT_ROWS=64, BN=128\n", .{});
                return error.TurboNaxSlotScatterRefused;
            }
            break :blk_otf16 !s2_direct and (ot_f16_raw == 1);
        } else !s2_direct and ((ot_rows_t == 64 and bn_t == 128) or (ot_f16_raw == 1));
        const tile_x = if (persist_s2) (parseEnvInt("TNX_MOE_S2_TILEX", 1) != 0) else (parseEnvInt("TNX_MOE_S2_TILEX", 0) != 0);
        const pt_max_s2: c_int = if (use_ptiles_s2) @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs)) else max_tiles;
        var pt_s2: ?PairTilesOut = if (use_ptiles_s2) try buildPairTiles(tiles, tcount, pt_max_s2, st) else null;
        defer if (pt_s2) |*pt| pt.deinit();
        const tiles_s2 = if (pt_s2) |pt| pt.tiles else tiles;
        const tcount_s2 = if (pt_s2) |pt| pt.count else tcount;
        const strip_raw = if (use_slot_scatter) parseEnvInt("TNX_MOE_S2_SLOT_STRIP", 0) else 0;
        if (use_slot_scatter and strip_raw != 0 and !(strip_raw >= bn_t and @rem(k_dim, strip_raw) == 0 and @rem(strip_raw, 4) == 0)) {
            std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: invalid TNX_MOE_S2_SLOT_STRIP={d} for BN={d}, K={d}\n", .{ strip_raw, bn_t, k_dim });
            return error.TurboNaxSlotScatterRefused;
        }
        const slot_strip: c_int = if (use_slot_scatter and strip_raw >= bn_t and @rem(k_dim, strip_raw) == 0 and @rem(strip_raw, 4) == 0) strip_raw else k_dim;
        const n_strips: c_int = if (use_slot_scatter) @divExact(k_dim, slot_strip) else 1;
        const slot_f32_raw = if (use_slot_scatter) parseEnvInt("TNX_MOE_S2_SLOT_F32", 1) else 1;
        if (use_slot_scatter and slot_f32_raw != 0 and slot_f32_raw != 1) {
            std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: invalid TNX_MOE_S2_SLOT_F32={d} (expected 0 or 1)\n", .{slot_f32_raw});
            return error.TurboNaxSlotScatterRefused;
        }
        const slot_dt: mlx.mlx_dtype = if (use_slot_scatter and slot_f32_raw == 0) .bfloat16 else .float32;
        const nrep_raw = parseEnvInt("TNX_MOE_S2_NREP", 1);
        const nrep_cand: c_int = if (nrep_raw == 4) 4 else if (nrep_raw == 2) 2 else 1;
        const cur_out_w: c_int = if (use_slot_scatter) slot_strip else k_dim;
        const n_rep: c_int = if (!persist_s2 and s2_pair == 1 and tile_x and bm_s2 == 64 and bm_in == 64 and bn_t == 128 and nsg_t == 8 and (s2_direct or ot_rows_t <= 16 or (ot_rows_t == 32 and ot_f16)) and @rem(cur_out_w, bn_t * nrep_cand) == 0)
            nrep_cand
        else
            1;
        const key = Stage2ScatterH8CfgKey{
            .m_rows = m_rows,
            .max_tiles = pt_max_s2,
            .k_dim = k_dim,
            .inter = inter,
            .topk = topk,
            .sc_dt = sc_dt,
            .ord_dt = ord_dt,
            .bm_t = bm_s2,
            .bm_in = bm_in,
            .bn_t = bn_t,
            .nsg_t = nsg_t,
            .ot_rows_t = ot_rows_t,
            .ot_f16 = ot_f16,
            .tile_x = tile_x,
            .expert_persist = persist_s2,
            .coalesce_tiles = s2_coalesce,
            .tile_pair = s2_pair,
            .grid_exp = grid_exp,
            .direct_scatter = s2_direct,
            .n_rep = n_rep,
        };
        if (det_i32_mode) {
            const det_key = Stage2DetI32CfgKey{ .base = key, .det_mode = det_mode_u8 };
            _ = std.c.pthread_mutex_lock(&g_fused_mu);
            const kcfg = g_stage2_det_i32_cfgs.get(det_key) orelse blk_d32: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                }
                try addDetI32Outputs(c, m_rows, k_dim, det_mode_u8);
                const n_blocks = @divTrunc(k_dim + bn_t - 1, bn_t);
                const nt_s2: c_int = nsg_t * 32;
                const tile_grid_s2: c_int = if (use_ptiles_s2) pt_max_s2 else if (!persist_s2 and bm_s2 < bm_in) max_tiles * @divExact(bm_in, bm_s2) else max_tiles;
                if (persist_s2) {
                    if (tile_x) {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, grid_exp, 1));
                    } else {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_exp * nt_s2, n_blocks, 1));
                    }
                } else if (tile_x) {
                    const n_grid_y: c_int = if (n_rep > 1) @divExact(n_blocks, n_rep) else n_blocks;
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid_s2 * nt_s2, n_grid_y, 1));
                } else {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, tile_grid_s2, 1));
                }
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s2, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ORD_T", ord_dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_s2));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_in));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_F16_T", @intFromBool(ot_f16)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERT_PERSIST", @intFromBool(persist_s2)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COALESCE_TILES", @intFromBool(s2_coalesce)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", s2_pair));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIRECT_SCATTER_T", @intFromBool(s2_direct)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_REP_T", n_rep));
                try g_stage2_det_i32_cfgs.put(std.heap.c_allocator, det_key, c);
                break :blk_d32 c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            const ins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles_s2, tcount_s2, order, scores };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            var out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
            if (opts.det5_defer_out) |d_out| {
                var y_acc = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(y_acc);
                var ovf_idx = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ovf_idx);
                var ovf_val = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ovf_val);
                var ovf_cnt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ovf_cnt);
                try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
                try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, out_vec, 1));
                try mlx.check(mlx.mlx_vector_array_get(&ovf_val, out_vec, 2));
                try mlx.check(mlx.mlx_vector_array_get(&ovf_cnt, out_vec, 3));
                const tbl = try buildDet5Table(ovf_idx, ovf_val, ovf_cnt, st);
                d_out.* = .{
                    .y_acc = y_acc,
                    .ht_key = tbl.ht_key,
                    .ht_val = tbl.ht_val,
                    .ovf_bloom = tbl.ovf_bloom,
                    .ht_stat = tbl.ht_stat,
                };
                return .{ .ctx = null };
            }
            return try dispatchDetI32Finalize(out_vec, shared_down_opt, gate_opt, m_rows, k_dim, det_mode_u8, out_dt, st);
        }
        if (use_slot_scatter) {
            const strips_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(strips_vec);
            var s_idx: c_int = 0;
            while (s_idx < n_strips) : (s_idx += 1) {
                const n_off: c_int = s_idx * slot_strip;
                const slot_key = Stage2SlotScatterCfgKey{ .base = key, .n_off = n_off, .n_strip = slot_strip, .slot_dt = slot_dt };
                _ = std.c.pthread_mutex_lock(&g_fused_mu);
                const kcfg = g_stage2_slot_scatter_cfgs.get(slot_key) orelse blk_scfg: {
                    const c = mlx.mlx_fast_metal_kernel_config_new();
                    errdefer {
                        _ = mlx.mlx_fast_metal_kernel_config_free(c);
                        _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                    }
                    const osh = [_]c_int{ total_pairs, slot_strip };
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, slot_dt));
                    const n_blocks = @divTrunc(slot_strip + bn_t - 1, bn_t);
                    const nt_s2: c_int = nsg_t * 32;
                    const tile_grid_s2: c_int = if (use_ptiles_s2) pt_max_s2 else if (!persist_s2 and bm_s2 < bm_in) max_tiles * @divExact(bm_in, bm_s2) else max_tiles;
                    if (persist_s2) {
                        if (tile_x) {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, grid_exp, 1));
                        } else {
                            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_exp * nt_s2, n_blocks, 1));
                        }
                    } else if (tile_x) {
                        const n_grid_y: c_int = if (n_rep > 1) @divExact(n_blocks, n_rep) else n_blocks;
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid_s2 * nt_s2, n_grid_y, 1));
                    } else {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, tile_grid_s2, 1));
                    }
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s2, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OFF", n_off));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_STRIP", slot_strip));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ORD_T", ord_dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SLOT_T", slot_dt));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_s2));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_in));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_F16_T", @intFromBool(ot_f16)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERT_PERSIST", @intFromBool(persist_s2)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COALESCE_TILES", @intFromBool(s2_coalesce)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", s2_pair));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIRECT_SCATTER_T", @intFromBool(s2_direct)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_REP_T", n_rep));
                    try g_stage2_slot_scatter_cfgs.put(std.heap.c_allocator, slot_key, c);
                    break :blk_scfg c;
                };
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                const ins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles_s2, tcount_s2, order, scores };
                const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
                defer _ = mlx.mlx_vector_array_free(in_vec);
                var out_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(out_vec);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
                var y_slots = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(y_slots);
                try mlx.check(mlx.mlx_vector_array_get(&y_slots, out_vec, 0));

                const strip_out = try reduceSlotScatter(y_slots, shared_down_opt, gate_opt, m_rows, slot_strip, k_dim, n_off, topk, out_dt, st);
                if (n_strips == 1) {
                    return strip_out;
                }
                defer _ = mlx.mlx_array_free(strip_out);
                try mlx.check(mlx.mlx_vector_array_append_value(strips_vec, strip_out));
            }
            var y_full = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y_full);
            try mlx.check(mlx.mlx_concatenate_axis(&y_full, strips_vec, 1, st));
            return y_full;
        }
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const kcfg = g_stage2_scatter_h8_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const osh = [_]c_int{ m_rows, k_dim };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
            const n_blocks = @divTrunc(k_dim + bn_t - 1, bn_t);
            const nt_s2: c_int = nsg_t * 32;
            const tile_grid_s2: c_int = if (use_ptiles_s2) pt_max_s2 else if (!persist_s2 and bm_s2 < bm_in) max_tiles * @divExact(bm_in, bm_s2) else max_tiles;
            if (persist_s2) {
                if (tile_x) {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, grid_exp, 1));
                } else {
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_exp * nt_s2, n_blocks, 1));
                }
            } else if (tile_x) {
                const n_grid_y: c_int = if (n_rep > 1) @divExact(n_blocks, n_rep) else n_blocks;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid_s2 * nt_s2, n_grid_y, 1));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * nt_s2, tile_grid_s2, 1));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_s2, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_IN", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ORD_T", ord_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_s2));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_in));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_F16_T", @intFromBool(ot_f16)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERT_PERSIST", @intFromBool(persist_s2)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COALESCE_TILES", @intFromBool(s2_coalesce)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", s2_pair));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIRECT_SCATTER_T", @intFromBool(s2_direct)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_REP_T", n_rep));
            try g_stage2_scatter_h8_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const ins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles_s2, tcount_s2, order, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
        y_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&y_f32, out_vec, 0));
    }

    if (with_shared) {
        defer _ = mlx.mlx_array_free(y_f32);
        return try moeFinalizeF32AddShared(y_f32, shared_down_opt.?, gate_opt.?, m_rows, k_dim, out_dt, st);
    }
    if (out_dt == .float32) return y_f32;
    defer _ = mlx.mlx_array_free(y_f32);
    var y_cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cast);
    try mlx.check(mlx.mlx_astype(&y_cast, y_f32, out_dt, st));
    return y_cast;
}

/// Decode multi-row (`M = 1..8`) Stage-1 gather-GEMV + SwiGLU + online `splitmix64` sign + `H=256` FWHT,
/// emitting pre-rotated `act_rot [m_rows * topk, inter]` in `out_dt`.
pub fn moeGemvStage1SwigluRotWithDtype(
    x_rot_f32: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const x_dt = mlx.mlx_array_dtype(x_rot_f32);
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;

    const total_pairs = m_rows * topk;
    const nb_inter = @divExact(inter, 256);
    const kern = try getStage1GemvKernel();
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);

    const osh = [_]c_int{ total_pairs, inter };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &osh, 2, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, nb_inter * 256, total_pairs, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "XT", x_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "IND_T", ind_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OT", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "K", k_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "INTER", inter));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "TOPK", topk));

    const ins = [_]mlx.mlx_array{ x_rot_f32, w_gu, ws_gu, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_rot);
    try mlx.check(mlx.mlx_vector_array_get(&act_rot, out_vec, 0));
    return act_rot;
}

/// Decode multi-row (`M = 1..8`) Stage-1 gather-GEMV + SwiGLU + online `splitmix64` sign + `H=256` FWHT,
/// outputting pre-rotated `act_rot [m_rows * topk, inter]` (`float32`).
pub fn moeGemvStage1SwigluRot(
    x_rot_f32: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeGemvStage1SwigluRotWithDtype(x_rot_f32, w_gu, ws_gu, inds, m_rows, k_dim, inter, topk, .float32, st);
}

/// Decode (`M = 1..16`) Stage-1 gather-GEMV over routed HINT8 experts + dense HINT8 `shared_gate_up` +
/// SwiGLU + online `splitmix64` sign + `H=256` FWHT -> `ACT_ROT [M*(topk+1), inter]` in `out_dt`.
pub fn moeGemvStage1SwigluRotWithShared(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [2*inter, k_dim] int8
    ws_sgu: mlx.mlx_array, // [k_dim/256, 2*inter] f32
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .int8 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;
    const wsg_sh = mlx.getShape(w_sgu);
    const wss_sh = mlx.getShape(ws_sgu);
    if (wsg_sh.len != 2 or wsg_sh[0] != 2 * inter or wsg_sh[1] != k_dim) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(k_dim, 256) or wss_sh[1] != 2 * inter) return error.TurboNaxBadShape;

    const total_pairs = m_rows * topk;
    const total_rows = m_rows * (topk + 1);
    const nb_inter = @divExact(inter, 256);
    const kern = try getStage1GemvSharedKernel();
    const key = Stage1H8SharedCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .inter = inter, .topk = topk, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage1_h8_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_rows, inter };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 256, total_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try g_stage1_h8_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w_gu, ws_gu, inds, w_sgu, ws_sgu };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_rot);
    try mlx.check(mlx.mlx_vector_array_get(&act_rot, out_vec, 0));
    return act_rot;
}

fn launchStage1V24(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu_opt: ?mlx.mlx_array,
    ws_sgu_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    n_out: c_int,
    topk: c_int,
    nsg: c_int,
    rows_sg: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or n_out < 1) {
        return error.TurboNaxBadShape;
    }
    if ((nsg != 4 and nsg != 8) or (rows_sg != 1 and rows_sg != 2)) {
        return error.TurboNaxBadShape;
    }
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .int8 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;

    const with_shared = w_sgu_opt != null and ws_sgu_opt != null;
    if (with_shared) {
        const w_sgu = w_sgu_opt.?;
        const ws_sgu = ws_sgu_opt.?;
        if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;
        const wsg_sh = mlx.getShape(w_sgu);
        const wss_sh = mlx.getShape(ws_sgu);
        if (wsg_sh.len != 2 or wsg_sh[0] != n_out or wsg_sh[1] != k_dim) return error.TurboNaxBadShape;
        if (wss_sh.len != 2 or wss_sh[0] != @divExact(k_dim, 256) or wss_sh[1] != n_out) return error.TurboNaxBadShape;
    }

    const total_pairs = m_rows * topk;
    const total_rows = if (with_shared) m_rows * (topk + 1) else total_pairs;
    const cols_per_tg = nsg * rows_sg;
    const n_blocks = @divTrunc(n_out + cols_per_tg - 1, cols_per_tg);
    const tg_threads = nsg * 32;
    const kern = try getStage1GemvV24Kernel(with_shared);
    const key = Stage1H8V24CfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .n_out = n_out,
        .topk = topk,
        .nsg = nsg,
        .rows_sg = rows_sg,
        .with_shared = with_shared,
        .x_dt = x_dt,
        .ind_dt = ind_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage1_h8_v24_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_rows, n_out };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * tg_threads, total_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try g_stage1_h8_v24_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ x_rot, w_gu, ws_gu, inds, w_sgu_opt.?, ws_sgu_opt.? };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ x_rot, w_gu, ws_gu, inds };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    }

    var y1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y1);
    try mlx.check(mlx.mlx_vector_array_get(&y1, out_vec, 0));
    return y1;
}

/// High-occupancy Stage-1 HINT8 gather-GEMV with inline dense `W_SGU [2*inter, k_dim]`,
/// emitting raw `Y1 [M*(topk+1), 2*inter]` in `out_dt` (`0 B` SMEM).
pub fn moeGemvStage1WithSharedOpts(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [2*inter, k_dim] int8
    ws_sgu: mlx.mlx_array, // [k_dim/256, 2*inter] f32
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    nsg: c_int,
    rows_sg: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    return launchStage1V24(x_rot, w_gu, ws_gu, inds, w_sgu, ws_sgu, m_rows, k_dim, 2 * inter, topk, nsg, rows_sg, out_dt, st);
}

fn defaultStage1NsgRowsSg() struct { nsg: c_int, rows_sg: c_int } {
    const nsg_cfg = parseEnvInt("TNX_H8_S1_NSG", 8);
    const rsg_cfg = parseEnvInt("TNX_H8_S1_ROWS_SG", 1);
    return .{
        .nsg = if (nsg_cfg == 4) 4 else 8,
        .rows_sg = if (rsg_cfg == 2) 2 else 1,
    };
}

/// High-occupancy routed-only Stage-1 HINT8 gather-GEMV (`0 B` SMEM, cached config, supports bf16/f16/f32 `x_rot`).
pub fn moeGemvStage1B256(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    n_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const cfg = defaultStage1NsgRowsSg();
    return launchStage1V24(x_rot, w_gu, ws_gu, inds, null, null, m_rows, k_dim, n_out, topk, cfg.nsg, cfg.rows_sg, out_dt, st);
}

/// Zero-dispatch deduplicated multi-token Stage-1 HINT8 gather-GEMV (`M = 2..8`, `M * topk <= 64`, `0 B` SMEM).
pub fn moeGemvStage1DedupB256(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    n_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const cfg = defaultStage1NsgRowsSg();
    return moeGemvStage1DedupB256WithOpts(x_rot, w_gu, ws_gu, inds, m_rows, k_dim, n_out, topk, cfg.nsg, cfg.rows_sg, out_dt, st);
}

/// Zero-dispatch deduplicated multi-token Stage-1 HINT8 gather-GEMV with explicit `NSG` (`4`/`8`) and `ROWS_SG` (`1`/`2`).
pub fn moeGemvStage1DedupB256WithOpts(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    n_out: c_int,
    topk: c_int,
    nsg: c_int,
    rows_sg: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const total_pairs = m_rows * topk;
    if (m_rows < 2 or m_rows > 8 or topk < 1 or total_pairs > 64 or k_dim < 256 or @rem(k_dim, 256) != 0 or n_out < 1) {
        return error.TurboNaxBadShape;
    }
    if ((nsg != 4 and nsg != 8) or (rows_sg != 1 and rows_sg != 2)) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .int8 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;

    const cols_per_tg = nsg * rows_sg;
    const n_blocks = @divTrunc(n_out + cols_per_tg - 1, cols_per_tg);
    const tg_threads = nsg * 32;
    const kern = try getStage1DedupKernel();
    const key = Stage1DedupH8CfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .n_out = n_out,
        .topk = topk,
        .nsg = nsg,
        .rows_sg = rows_sg,
        .x_dt = x_dt,
        .ind_dt = ind_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage1_dedup_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_pairs, n_out };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * tg_threads, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try g_stage1_dedup_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w_gu, ws_gu, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var y1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y1);
    try mlx.check(mlx.mlx_vector_array_get(&y1, out_vec, 0));
    return y1;
}

/// High-occupancy Stage-1 HINT8 gather-GEMV with inline dense `W_SGU` (tuned default occupancy).
pub fn moeGemvStage1WithShared(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [2*inter, k_dim] int8
    ws_sgu: mlx.mlx_array, // [k_dim/256, 2*inter] f32
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const cfg = defaultStage1NsgRowsSg();
    return moeGemvStage1WithSharedOpts(x_rot, w_gu, ws_gu, inds, w_sgu, ws_sgu, m_rows, k_dim, inter, topk, cfg.nsg, cfg.rows_sg, out_dt, st);
}

/// Multi-token weight-shared Stage-1 HINT8 gather-GEMV + shared `W_SGU` (`M_TOK = 1..8`, `0 B` SMEM).
pub fn moeGemvStage1WithSharedM(
    x_rot: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [2*inter, k_dim] int8
    ws_sgu: mlx.mlx_array, // [k_dim/256, 2*inter] f32
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or m_rows > 8 or topk < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const n_out = 2 * inter;
    const cfg = defaultStage1NsgRowsSg();
    const nsg = cfg.nsg;
    const rows_sg = cfg.rows_sg;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_gu) != .int8 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;
    const wsg_sh = mlx.getShape(w_sgu);
    const wss_sh = mlx.getShape(ws_sgu);
    if (wsg_sh.len != 2 or wsg_sh[0] != n_out or wsg_sh[1] != k_dim) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(k_dim, 256) or wss_sh[1] != n_out) return error.TurboNaxBadShape;

    const total_pairs = m_rows * topk;
    const total_rows = m_rows * (topk + 1);
    const cols_per_tg = nsg * rows_sg;
    const n_blocks = @divTrunc(n_out + cols_per_tg - 1, cols_per_tg);
    const tg_threads = nsg * 32;
    const kern = try getStage1SharedMKernel();
    const key = Stage1SharedMCfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .n_out = n_out,
        .topk = topk,
        .nsg = nsg,
        .rows_sg = rows_sg,
        .x_dt = x_dt,
        .ind_dt = ind_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage1_shared_m_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_rows, n_out };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * tg_threads, total_pairs + 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_OUT", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try g_stage1_shared_m_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w_gu, ws_gu, inds, w_sgu, ws_sgu };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var y1 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y1);
    try mlx.check(mlx.mlx_vector_array_get(&y1, out_vec, 0));
    return y1;
}

fn launchStage2Wsum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_dim < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const act_dt = mlx.mlx_array_dtype(act_rot);
    const ind_dt = mlx.mlx_array_dtype(inds);
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        const gsh = mlx.getShape(gate_opt.?);
        if (gsh.len == 1 and gsh[0] == m_rows) {
            try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
        } else {
            try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, st));
        }
    }

    const kern = try getStage2GemvKernel(with_shared);
    const key = Stage2H8CfgKey{ .m_rows = m_rows, .k_dim = k_dim, .inter = inter, .topk = topk, .with_shared = with_shared, .act_dt = act_dt, .ind_dt = ind_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage2_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        const n_blocks = @divTrunc(k_dim + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try g_stage2_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    }

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, out_vec, 0));
    return y_out;
}

/// Decode multi-row (`M = 1..8`) Stage-2 gather-GEMV across `topk` experts + weighted sum,
/// writing `out [m_rows, k_dim]` (`out_dt`) directly without materializing `[M * topk, K]`.
pub fn moeGemvStage2WeightedSum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2Wsum(act_rot, w_dn, ws_dn, inds, scores, null, null, m_rows, k_dim, inter, topk, out_dt, st);
}

/// Decode multi-row (`M = 1..8`) Stage-2 gather-GEMV + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvStage2WeightedSumShared(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2Wsum(act_rot, w_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_dim, inter, topk, out_dt, st);
}

fn defaultStage2DedupNsg() c_int {
    const nsg_cfg = parseEnvInt("TNX_H8_S2_NSG", 4);
    return if (nsg_cfg == 8) 8 else 4;
}

fn launchStage2DedupWsum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    nsg: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const total_pairs = m_rows * topk;
    if (m_rows < 2 or m_rows > 8 or topk < 1 or total_pairs > 64 or k_dim < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (nsg != 4 and nsg != 8) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_rot);
    const ind_dt = mlx.mlx_array_dtype(inds);
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .int8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        const gsh = mlx.getShape(gate_opt.?);
        if (gsh.len == 1 and gsh[0] == m_rows) {
            try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
        } else {
            try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, st));
        }
    }

    const kern = try getStage2DedupKernel(with_shared);
    const key = Stage2DedupH8CfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .inter = inter,
        .topk = topk,
        .nsg = nsg,
        .with_shared = with_shared,
        .act_dt = act_dt,
        .ind_dt = ind_dt,
        .sc_dt = sc_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage2_dedup_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_dim };
        const n_blocks = @divTrunc(k_dim + nsg - 1, nsg);
        const tg = nsg * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try g_stage2_dedup_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    }

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, out_vec, 0));
    return y_out;
}

/// Zero-dispatch deduplicated multi-token (`M = 2..8`, `M * topk <= 64`) Stage-2 gather-GEMV + weighted sum.
pub fn moeGemvStage2DedupWeightedSum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2DedupWsum(act_rot, w_dn, ws_dn, inds, scores, null, null, m_rows, k_dim, inter, topk, defaultStage2DedupNsg(), out_dt, st);
}

/// Zero-dispatch deduplicated multi-token (`M = 2..8`, `M * topk <= 64`) Stage-2 gather-GEMV + weighted sum + shared-expert add.
pub fn moeGemvStage2DedupWeightedSumShared(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2DedupWsum(act_rot, w_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_dim, inter, topk, defaultStage2DedupNsg(), out_dt, st);
}

/// Zero-dispatch deduplicated multi-token Stage-2 gather-GEMV + weighted sum + shared add with explicit `NSG` (`4` or `8`).
pub fn moeGemvStage2DedupWeightedSumSharedWithNsg(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    nsg: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2DedupWsum(act_rot, w_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_dim, inter, topk, nsg, out_dt, st);
}

/// Decode (`M = 1..16`) Stage-2 gather-GEMV across `topk` HINT8 experts + inline HINT8 `shared_down [k_dim, inter]` +
/// `sigmoid(gate_logit)` add in 1 dispatch, reading `ACT_ROT [M*(topk+1), inter]`.
pub fn moeGemvStage2WeightedSumInlineShared(
    act_rot_all: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_dim, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_dim] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_dim < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const act_dt = mlx.mlx_array_dtype(act_rot_all);
    const ind_dt = mlx.mlx_array_dtype(inds);
    const sc_dt = mlx.mlx_array_dtype(scores);
    const gt_dt = mlx.mlx_array_dtype(gate_logit);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .int8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sdn) != .int8 or mlx.mlx_array_dtype(ws_sdn) != .float32) return error.TurboNaxBadShape;
    const wsd_sh = mlx.getShape(w_sdn);
    const wss_sh = mlx.getShape(ws_sdn);
    if (wsd_sh.len != 2 or wsd_sh[0] != k_dim or wsd_sh[1] != inter) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(inter, 256) or wss_sh[1] != k_dim) return error.TurboNaxBadShape;

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    const gsh = mlx.getShape(gate_logit);
    if (gsh.len == 1 and gsh[0] == m_rows) {
        try mlx.check(mlx.mlx_array_set(&gate_1d, gate_logit));
    } else {
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, st));
    }

    const kern = try getStage2GemvInlineSharedKernel();
    const key = Stage2H8InlineSharedCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .inter = inter, .topk = topk, .act_dt = act_dt, .ind_dt = ind_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage2_h8_inline_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_dim };
        const n_blocks = @divTrunc(k_dim + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_stage2_h8_inline_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ act_rot_all, w_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_1d };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, out_vec, 0));
    return y_out;
}

/// W8A8 decode Stage-1/Stage-2 gather-GEMV (`int8 x int8 -> int32` per 256-block):
/// `xq [M, K]` int8, `xs [M, K/256]` f32, `w [E, N, K]` int8, `ws [E, N, K/256]` f32, `inds [total_pairs]`.
pub fn moeGemvB256I8(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n_out: c_int,
    k_dim: c_int,
    topk: c_int,
    is_stage1: bool,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n_out < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or topk < 1) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(xs) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const kern = try getStage1GemvI8Kernel();
    const key = GemvI8H8CfgKey{ .total_pairs = total_pairs, .n_out = n_out, .k_dim = k_dim, .topk = topk, .is_stage1 = is_stage1, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_gemv_i8_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_pairs, n_out };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        const n_blocks = @divTrunc(n_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try g_gemv_i8_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ xq, xs, w, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, out_vec, 0));
    return y_out;
}

fn launchStage2WsumI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_dim < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(act_s) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        const gsh = mlx.getShape(gate_opt.?);
        if (gsh.len == 1 and gsh[0] == m_rows) {
            try mlx.check(mlx.mlx_array_set(&gate_1d, gate_opt.?));
        } else {
            try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, st));
        }
    }

    const kern = try getStage2GemvI8Kernel(with_shared);
    const key = Stage2I8H8CfgKey{ .m_rows = m_rows, .k_dim = k_dim, .inter = inter, .topk = topk, .with_shared = with_shared, .ind_dt = ind_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage2_i8_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ m_rows, k_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        const n_blocks = @divTrunc(k_dim + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "SC_T", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try g_stage2_i8_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_q, act_s, w_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    } else {
        const ins = [_]mlx.mlx_array{ act_q, act_s, w_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));
    }

    var y_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_out);
    try mlx.check(mlx.mlx_vector_array_get(&y_out, out_vec, 0));
    return y_out;
}

/// W8A8 decode Stage-2 gather-GEMV across `topk` experts + weighted sum (`int8 x int8 -> int32` per 256-block):
/// `act_q [total_pairs, inter]` int8, `act_s [inter/256, total_pairs]` f32 (from `swigluQuantHint8`).
pub fn moeGemvStage2WeightedSumI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2WsumI8(act_q, act_s, w_dn, ws_dn, inds, scores, null, null, m_rows, k_dim, inter, topk, out_dt, st);
}

/// W8A8 decode Stage-2 gather-GEMV across `topk` experts + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvStage2WeightedSumSharedI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    inter: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchStage2WsumI8(act_q, act_s, w_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_dim, inter, topk, out_dt, st);
}

pub const RotRouterGateOut = struct {
    x_rot: mlx.mlx_array, // [M, K] (rot_dt)
    r_logits: mlx.mlx_array, // [M, E] bfloat16
    sg_logit: mlx.mlx_array, // [M, 1] bfloat16

    pub fn deinit(self: *RotRouterGateOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.r_logits.ctx != null) _ = mlx.mlx_array_free(self.r_logits);
        if (self.sg_logit.ctx != null) _ = mlx.mlx_array_free(self.sg_logit);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .r_logits = .{ .ctx = null },
            .sg_logit = .{ .ctx = null },
        };
    }
};

/// Fused MoE prologue (`M = 1..16`): RotateBlock(`x`) + router GEMV + shared_expert_gate dot in 1 dispatch.
pub fn moeRotRouterGate(
    x: mlx.mlx_array, // [M, K] bf16
    w_r: mlx.mlx_array, // [K, E] bf16 (pre-transposed)
    w_sg: mlx.mlx_array, // [K, 1] bf16 (pre-transposed)
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !RotRouterGateOut {
    const xsh = mlx.getShape(x);
    const rsh = mlx.getShape(w_r);
    const sgh = mlx.getShape(w_sg);
    if (xsh.len != 2 or rsh.len != 2 or sgh.len != 2) return error.TurboNaxBadShape;
    const m_rows = xsh[0];
    const k_dim = xsh[1];
    const e_cnt = rsh[1];
    if (m_rows < 1 or m_rows > 16 or k_dim < 256 or k_dim > 4096 or @rem(k_dim, 256) != 0 or e_cnt < 16 or @rem(e_cnt, 16) != 0) {
        return error.TurboNaxBadShape;
    }
    if (rsh[0] != k_dim or sgh[0] != k_dim or sgh[1] != 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_r) != .bfloat16 or mlx.mlx_array_dtype(w_sg) != .bfloat16) {
        return error.TurboNaxBadShape;
    }
    if (rot_dt != .bfloat16 and rot_dt != .float32) return error.TurboNaxBadShape;

    const kern = try getRotRouterGateKernel();
    const key = RotRouterGateCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .e_cnt = e_cnt, .rot_dt = rot_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_rot_router_gate_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const xr_sh = [_]c_int{ m_rows, k_dim };
        const rl_sh = [_]c_int{ m_rows, e_cnt };
        const sg_sh = [_]c_int{ m_rows, 1 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xr_sh, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &rl_sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sg_sh, 2, .bfloat16));
        const gx = (1 + @divExact(e_cnt, 8)) * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", rot_dt));
        try g_rot_router_gate_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x, w_r, w_sg };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var out: RotRouterGateOut = .{
        .x_rot = mlx.mlx_array_new(),
        .r_logits = mlx.mlx_array_new(),
        .sg_logit = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.x_rot, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.r_logits, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.sg_logit, out_vec, 2));
    return out;
}

/// Multi-token weight-shared MoE prologue (`M = 1..7`): RotateBlock(`x`) + shared router GEMV + gate dot in 1 dispatch.
pub fn moeRotRouterGateSharedM(
    x: mlx.mlx_array, // [M, K] bf16
    w_r: mlx.mlx_array, // [K, E] bf16 (pre-transposed)
    w_sg: mlx.mlx_array, // [K, 1] bf16 (pre-transposed)
    rot_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !RotRouterGateOut {
    const xsh = mlx.getShape(x);
    const rsh = mlx.getShape(w_r);
    const sgh = mlx.getShape(w_sg);
    if (xsh.len != 2 or rsh.len != 2 or sgh.len != 2) return error.TurboNaxBadShape;
    const m_rows = xsh[0];
    const k_dim = xsh[1];
    const e_cnt = rsh[1];
    if (m_rows < 1 or m_rows > 7 or k_dim < 256 or k_dim > 4096 or @rem(k_dim, 256) != 0 or e_cnt < 16 or @rem(e_cnt, 16) != 0) {
        return error.TurboNaxBadShape;
    }
    if (rsh[0] != k_dim or sgh[0] != k_dim or sgh[1] != 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_r) != .bfloat16 or mlx.mlx_array_dtype(w_sg) != .bfloat16) {
        return error.TurboNaxBadShape;
    }
    if (rot_dt != .bfloat16 and rot_dt != .float32) return error.TurboNaxBadShape;

    const kern = try getRotRouterGateSharedMKernel();
    const key = RotRouterGateCfgKey{ .m_rows = m_rows, .k_dim = k_dim, .e_cnt = e_cnt, .rot_dt = rot_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_rot_router_gate_shared_m_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const xr_sh = [_]c_int{ m_rows, k_dim };
        const rl_sh = [_]c_int{ m_rows, e_cnt };
        const sg_sh = [_]c_int{ m_rows, 1 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &xr_sh, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &rl_sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sg_sh, 2, .bfloat16));
        const gx = (m_rows + @divExact(e_cnt, 8)) * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, gx, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", rot_dt));
        try g_rot_router_gate_shared_m_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x, w_r, w_sg };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var out: RotRouterGateOut = .{
        .x_rot = mlx.mlx_array_new(),
        .r_logits = mlx.mlx_array_new(),
        .sg_logit = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.x_rot, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.r_logits, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.sg_logit, out_vec, 2));
    return out;
}

pub const RouterTopKGateOut = struct {
    inds_u32: mlx.mlx_array, // [M * topk] uint32
    scores: mlx.mlx_array, // [M * topk] out_dt
    sg_logit: mlx.mlx_array, // [M] out_dt

    pub fn deinit(self: *RouterTopKGateOut) void {
        if (self.inds_u32.ctx != null) _ = mlx.mlx_array_free(self.inds_u32);
        if (self.scores.ctx != null) _ = mlx.mlx_array_free(self.scores);
        if (self.sg_logit.ctx != null) _ = mlx.mlx_array_free(self.sg_logit);
        self.* = .{
            .inds_u32 = .{ .ctx = null },
            .scores = .{ .ctx = null },
            .sg_logit = .{ .ctx = null },
        };
    }
};

/// Fused MoE router GEMV (`X @ W_R`) + softmax + top-K + normalize + `shared_expert_gate` dot (`X @ W_SG`)
/// in 1 Metal dispatch, directly emitting flat `inds_u32 [M * topk]`, `scores [M * topk]`, `sg_logit [M]`.
pub fn moeRouterTopKGate(
    x: mlx.mlx_array, // [M, K] bf16/f16
    w_r: mlx.mlx_array, // [K, E] bf16/f16 (pre-transposed)
    w_sg: mlx.mlx_array, // [K, 1] bf16/f16 (pre-transposed)
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !RouterTopKGateOut {
    const xsh = mlx.getShape(x);
    const rsh = mlx.getShape(w_r);
    const sgh = mlx.getShape(w_sg);
    if (xsh.len != 2 or rsh.len != 2 or sgh.len != 2) return error.TurboNaxBadShape;
    const m_rows = xsh[0];
    const k_dim = xsh[1];
    const e_cnt = rsh[1];
    if (m_rows < 1 or m_rows > 16 or k_dim < 1 or e_cnt < topk or e_cnt > 2048 or topk < 1 or topk > 32) {
        return error.TurboNaxBadShape;
    }
    if (rsh[0] != k_dim or sgh[0] != k_dim or sgh[1] != 1) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(x);
    if (in_dt != .bfloat16 and in_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_r) != in_dt or mlx.mlx_array_dtype(w_sg) != in_dt) {
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    const nsg: c_int = if (k_dim <= 2048 and e_cnt <= 256) 16 else 8;
    const tg: c_int = nsg * 32;

    const kern = try getRouterTopKGateKernel();
    const key = RouterTopKGateCfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .e_cnt = e_cnt,
        .topk = topk,
        .nsg = nsg,
        .in_dt = in_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_router_topk_gate_cfgs.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const pair_sh = [_]c_int{m_rows * topk};
        const sg_sh = [_]c_int{m_rows};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 1, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sg_sh, 1, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg));
        try g_router_topk_gate_cfgs.put(std.heap.c_allocator, key, cfg);
        break :blk_cfg cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x, w_r, w_sg };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var out: RouterTopKGateOut = .{
        .inds_u32 = mlx.mlx_array_new(),
        .scores = mlx.mlx_array_new(),
        .sg_logit = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.inds_u32, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scores, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.sg_logit, out_vec, 2));
    return out;
}

/// HINT8 INT8 NAX fused prefill MoE router (`XQ[M, K] @ WR_Q[E, K]^T` with `B256F` scales) +
/// rotated `shared_expert_gate` dot (`XQ * XS @ WSG_ROT[K]`, zero BF16 `X` reads) +
/// chunked 16-row FP32 SMEM staging (`<= 16 KB`) + exact FP32 softmax + top-K + normalize in 1 dispatch.
pub fn moeRouterTopKGatePrefillI8(
    xq: mlx.mlx_array, // [M, K] int8
    xs: mlx.mlx_array, // [K/256, M] float32
    wr_q: mlx.mlx_array, // [E, K] int8
    wr_s: mlx.mlx_array, // [K/256, E] float32
    wsg_rot: mlx.mlx_array, // [K] float32
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !RouterTopKGateOut {
    const xq_sh = mlx.getShape(xq);
    const xs_sh = mlx.getShape(xs);
    const wrq_sh = mlx.getShape(wr_q);
    const wrs_sh = mlx.getShape(wr_s);
    const wsg_sh = mlx.getShape(wsg_rot);
    if (xq_sh.len != 2 or xs_sh.len != 2 or wrq_sh.len != 2 or wrs_sh.len != 2 or wsg_sh.len != 1) {
        return error.TurboNaxBadShape;
    }
    const m_rows = xq_sh[0];
    const k_dim = xq_sh[1];
    const e_cnt = wrq_sh[0];
    if (m_rows < 1 or k_dim < 256 or @rem(k_dim, 256) != 0 or e_cnt < topk or e_cnt > 256 or topk < 1 or topk > 16) {
        return error.TurboNaxBadShape;
    }
    const nb_k = @divExact(k_dim, 256);
    if (xs_sh[0] != nb_k or xs_sh[1] != m_rows) return error.TurboNaxBadShape;
    if (wrq_sh[1] != k_dim or wrs_sh[0] != nb_k or wrs_sh[1] != e_cnt) return error.TurboNaxBadShape;
    if (wsg_sh[0] != k_dim) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(wr_q) != .int8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(wr_s) != .float32 or mlx.mlx_array_dtype(wsg_rot) != .float32) {
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    var xq_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xq_c);
    try mlx.check(mlx.mlx_contiguous(&xq_c, xq, false, st));
    var xs_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs_c);
    try mlx.check(mlx.mlx_contiguous(&xs_c, xs, false, st));
    var wrq_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wrq_c);
    try mlx.check(mlx.mlx_contiguous(&wrq_c, wr_q, false, st));
    var wrs_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wrs_c);
    try mlx.check(mlx.mlx_contiguous(&wrs_c, wr_s, false, st));
    var wsg_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_c);
    try mlx.check(mlx.mlx_contiguous(&wsg_c, wsg_rot, false, st));

    const bm_raw = parseEnvInt("TNX_MOE_ROUTER_I8_BM", 32);
    const bm_t: c_int = if (bm_raw == 16) 16 else if (bm_raw == 64) 64 else 32;
    const nsg_raw = parseEnvInt("TNX_MOE_ROUTER_I8_NSG", 8);
    const nsg_t: c_int = if (nsg_raw == 8) 8 else 8;

    const kern = try getRouterTopKGatePrefillI8Kernel();
    const key = RouterTopKGatePrefillI8CfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .e_cnt = e_cnt,
        .topk = topk,
        .bm_t = bm_t,
        .nsg_t = nsg_t,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_router_topk_gate_prefill_i8_cfgs.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const nt: c_int = nsg_t * 32;
        const m_tiles: c_int = @divTrunc(m_rows + bm_t - 1, bm_t);
        const pair_sh = [_]c_int{m_rows * topk};
        const sc_sh = [_]c_int{ m_rows, topk };
        const sg_sh = [_]c_int{m_rows};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sc_sh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sg_sh, 1, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_tiles * nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_T", bm_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG_T", nsg_t));
        try g_router_topk_gate_prefill_i8_cfgs.put(std.heap.c_allocator, key, cfg);
        break :blk_cfg cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ xq_c, xs_c, wrq_c, wrs_c, wsg_c };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var out: RouterTopKGateOut = .{
        .inds_u32 = mlx.mlx_array_new(),
        .scores = mlx.mlx_array_new(),
        .sg_logit = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.inds_u32, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scores, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.sg_logit, out_vec, 2));
    return out;
}

/// Fused prefill MoE router NAX matmul (`X[M, K] @ W_R[K, E]`) + `shared_expert_gate` dot (`X @ W_SG[K, 1]`) +
/// exact f32 softmax + top-K + normalize in 1 Metal dispatch, emitting `inds_u32 [M * topk]`,
/// `scores [M, topk]`, `sg_logit [M]`.
pub fn moeRouterTopKGatePrefill(
    x: mlx.mlx_array, // [M, K] bf16/f16
    w_r: mlx.mlx_array, // [K, E] bf16/f16 (pre-transposed)
    w_sg: mlx.mlx_array, // [K, 1] bf16/f16 (pre-transposed)
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !RouterTopKGateOut {
    const xsh = mlx.getShape(x);
    const rsh = mlx.getShape(w_r);
    const sgh = mlx.getShape(w_sg);
    if (xsh.len != 2 or rsh.len != 2 or sgh.len != 2) return error.TurboNaxBadShape;
    const m_rows = xsh[0];
    const k_dim = xsh[1];
    const e_cnt = rsh[1];
    if (m_rows < 1 or k_dim < 64 or @rem(k_dim, 64) != 0 or e_cnt < topk or e_cnt > 256 or topk < 1 or topk > 16) {
        return error.TurboNaxBadShape;
    }
    if (rsh[0] != k_dim or sgh[0] != k_dim or sgh[1] != 1) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(x);
    if (in_dt != .bfloat16 and in_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_r) != in_dt or mlx.mlx_array_dtype(w_sg) != in_dt) {
        return error.TurboNaxBadShape;
    }
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;

    var x_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c);
    try mlx.check(mlx.mlx_contiguous(&x_c, x, false, st));
    var wr_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_c);
    try mlx.check(mlx.mlx_contiguous(&wr_c, w_r, false, st));
    var wsg_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_c);
    try mlx.check(mlx.mlx_contiguous(&wsg_c, w_sg, false, st));

    const bm_raw = parseEnvInt("TNX_MOE_ROUTER_PF_BM", 16);
    const bm_t: c_int = if (bm_raw == 32) 32 else 16;
    const nsg_raw = parseEnvInt("TNX_MOE_ROUTER_PF_NSG", 8);
    const nsg_t: c_int = if (bm_t == 32 and nsg_raw == 16) 16 else 8;
    const dyn_t: c_int = if (parseEnvInt("TNX_MOE_ROUTER_PF_DYN", 0) != 0) 1 else 0;

    const kern = try getRouterTopKGatePrefillKernel();
    const key = RouterTopKGatePrefillCfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .e_cnt = e_cnt,
        .topk = topk,
        .bm_t = bm_t,
        .nsg_t = nsg_t,
        .dyn_t = dyn_t,
        .in_dt = in_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_router_topk_gate_prefill_cfgs.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const nt: c_int = nsg_t * 32;
        const m_tiles: c_int = @divTrunc(m_rows + bm_t - 1, bm_t);
        const pair_sh = [_]c_int{m_rows * topk};
        const sc_sh = [_]c_int{ m_rows, topk };
        const sg_sh = [_]c_int{m_rows};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sc_sh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sg_sh, 1, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_tiles * nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_T", bm_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG_T", nsg_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DYN_T", dyn_t));
        try g_router_topk_gate_prefill_cfgs.put(std.heap.c_allocator, key, cfg);
        break :blk_cfg cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_c, wr_c, wsg_c };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var out: RouterTopKGateOut = .{
        .inds_u32 = mlx.mlx_array_new(),
        .scores = mlx.mlx_array_new(),
        .sg_logit = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.inds_u32, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scores, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.sg_logit, out_vec, 2));
    return out;
}

/// Fused dense Stage-1 HINT8 B256F NAX GEMM (`BM=16, BN=256, NSG=8`, `SMEM=8192B`) +
/// SwiGLU + `splitmix64` sign + `H=256` FWHT + symmetric int8 quantization (`B256F`),
/// directly emitting `(act_q [M, INTER] int8, act_s [INTER / 256, M] f32)` from
/// `(xq [M, K] int8, xs [K / 256, M] f32)` and 2D weight `(w_gu [2*INTER, K] int8, ws_gu [K/256, 2*INTER] f32)`.
pub fn gemmI8BlockSwigluQuant(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    st: mlx.mlx_stream,
) !QuantI8 {
    const xsh = mlx.getShape(xq);
    const wsh = mlx.getShape(w_gu);
    const xssh = mlx.getShape(xs);
    const wssh = mlx.getShape(ws_gu);
    if (xsh.len != 2 or wsh.len != 2 or xssh.len != 2 or wssh.len != 2) return error.TurboNaxBadShape;
    const m_rows = xsh[0];
    const k_dim = xsh[1];
    if (m_rows < 1 or k_dim < 256 or @rem(k_dim, 256) != 0) return error.TurboNaxBadShape;
    if (wsh[1] != k_dim or wsh[0] < 512 or @rem(wsh[0], 512) != 0) return error.TurboNaxBadShape;
    const inter = @divExact(wsh[0], 2);
    const nb_k = @divExact(k_dim, 256);
    if (xssh[0] != nb_k or xssh[1] != m_rows) return error.TurboNaxBadShape;
    if (wssh[0] != nb_k or wssh[1] != 2 * inter) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu) != .int8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;

    var xq_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xq_c);
    try mlx.check(mlx.mlx_contiguous(&xq_c, xq, false, st));
    var w_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_c);
    try mlx.check(mlx.mlx_contiguous(&w_c, w_gu, false, st));
    var xs_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs_c);
    try mlx.check(mlx.mlx_contiguous(&xs_c, xs, false, st));
    var ws_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_c);
    try mlx.check(mlx.mlx_contiguous(&ws_c, ws_gu, false, st));

    const ins = [_]mlx.mlx_array{ xq_c, w_c, xs_c, ws_c };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);

    if (parseEnvInt("TNX_DENSE_S1_FAST", 0) != 0) {
        const kern_f = try getDenseStage1FastKernel();
        const bm_default_f: c_int = if (m_rows <= 32) 32 else 64;
        const bm_raw_f = parseEnvInt("TNX_DENSE_S1_FAST_BM", bm_default_f);
        const bm_f: c_int = if (bm_raw_f == 128) 128 else if (bm_raw_f == 32) 32 else 64;
        const bn_f: c_int = 256;
        const dual_raw_f = parseEnvInt("TNX_DENSE_S1_FAST_DUAL", 1);
        const dual_f: c_int = if (bm_f == 128) 1 else if (dual_raw_f == 0) 0 else 1;
        const nsg_default_f: c_int = if (bm_f == 128 or (bm_f == 64 and dual_f != 0)) 16 else 8;
        const nsg_raw_f = parseEnvInt("TNX_DENSE_S1_FAST_NSG", nsg_default_f);
        const nsg_f: c_int = if (bm_f == 128) 16 else if (nsg_raw_f == 16) 16 else 8;
        const ot_rows_f: c_int = if (nsg_f == 16 and bm_f >= 64) 16 else 8;
        const sgb_raw_f = parseEnvInt("TNX_DENSE_S1_FAST_SGB", 4);
        const sgb_f: c_int = @max(@as(c_int, 1), @min(@min(@as(c_int, 8), nb_k), sgb_raw_f));
        const swz_raw_f = parseEnvInt("TNX_DENSE_S1_FAST_SWZ", 3);
        const swz_f: c_int = @max(@as(c_int, 0), @min(@as(c_int, 5), swz_raw_f));
        const fkey = DenseStage1FastCfgKey{
            .m_rows = m_rows,
            .inter = inter,
            .k_dim = k_dim,
            .bm_t = bm_f,
            .bn_t = bn_f,
            .nsg_t = nsg_f,
            .sgb_t = sgb_f,
            .dual_t = dual_f,
            .swz_t = swz_f,
            .ot_rows_t = ot_rows_f,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const fcfg = g_dense_stage1_fast_cfgs.get(fkey) orelse blk_fcfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const nt: c_int = nsg_f * 32;
            const nb_i = @divExact(inter, 256);
            const m_tiles = @divTrunc(m_rows + bm_f - 1, bm_f);
            const grid_tg: c_int = if (swz_f == 0)
                m_tiles * nb_i
            else blk_swz: {
                const grp = @min(@as(c_int, 1) << @intCast(swz_f), m_tiles);
                const gc = @min(@as(c_int, 1) << @intCast(swz_f), nb_i);
                const bm_blocks = @divTrunc(m_tiles + grp - 1, grp);
                const bn_blocks = @divTrunc(nb_i + gc - 1, gc);
                break :blk_swz bm_blocks * grp * bn_blocks * gc;
            };
            const qsh = [_]c_int{ m_rows, inter };
            const ssh = [_]c_int{ nb_i, m_rows };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_tg * nt, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_f));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_f));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_f));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SGB_T", sgb_f));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DUAL_T", dual_f));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SWZ_T", swz_f));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_f));
            try g_dense_stage1_fast_cfgs.put(std.heap.c_allocator, fkey, c);
            break :blk_fcfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern_f, in_vec, fcfg, st));

        var act_q = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act_q);
        var act_s = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(act_s);
        try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
        return .{ .q = act_q, .s = act_s };
    }

    const kern = try getDenseStage1Kernel();
    const bm_default: c_int = if (m_rows >= 32) 32 else 16;
    const bm_raw = parseEnvInt("TNX_DENSE_S1_BM", bm_default);
    const bm_t: c_int = if (bm_raw == 128) 128 else if (bm_raw == 64) 64 else if (bm_raw == 32) 32 else 16;
    const bn_raw = parseEnvInt("TNX_DENSE_S1_BN", 256);
    const bn_t: c_int = if (bn_raw == 128) 128 else 256;
    const nsg_default: c_int = if (bm_t >= 64 and bn_t == 256) 16 else 8;
    const nsg_raw = parseEnvInt("TNX_DENSE_S1_NSG", nsg_default);
    const nsg_t: c_int = if (nsg_raw == 16 and bm_t * bn_t >= 2048) 16 else if (nsg_raw == 4 and bm_t * bn_t <= 8192) 4 else 8;
    const sgb_raw = parseEnvInt("TNX_DENSE_S1_SGB", 4);
    const sgb_t: c_int = @max(@as(c_int, 1), @min(@as(c_int, 8), sgb_raw));
    const key = DenseStage1SwigluCfgKey{ .m_rows = m_rows, .inter = inter, .k_dim = k_dim, .bm_t = bm_t, .bn_t = bn_t, .nsg_t = nsg_t, .sgb_t = sgb_t };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_dense_stage1_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const nt: c_int = nsg_t * 32;
        const nb_i = @divExact(inter, 256);
        const grid_tg = @divTrunc(m_rows + bm_t - 1, bm_t) * nb_i;
        const qsh = [_]c_int{ m_rows, inter };
        const ssh = [_]c_int{ nb_i, m_rows };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_tg * nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", bm_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SGB_T", sgb_t));
        try g_dense_stage1_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

fn zeroArray(shape_slice: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, st));
    return out;
}

/// Prewarm Qwen4 MoE prefill Metal PSOs on tiny dummy tensors during model load so Chunk 1 (`S=8192`)
/// avoids cold JIT compilation for parallel route sort (`MODE 8/9/10`), Stage-1 (`MODE 20` + `MODE 25/26`
/// if split is enabled), Stage-2 (`MODE 2` for both `BM=64` and `BM=32`), and shared `gemmI8Block`.
pub fn prewarmPrefillPsos(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return;
    const root = @import("../root.zig");

    const bm_raw = parseEnvInt("TNX_MOE_BM", 64);
    const bm_tile: c_int = if (bm_raw == 128) 128 else if (bm_raw == 32) 32 else 64;
    const m_small: c_int = 8;
    const topk: c_int = 8;
    const pairs_small: c_int = m_small * topk;
    const pairs_large: c_int = 8200; // > 8192 so MODE 8/9/10 parallel route sort is compiled
    const e_full: c_int = 256;
    const e_dummy: c_int = 2;
    const k_dim: c_int = 2048;
    const inter: c_int = 512;
    const kg = @divExact(k_dim, 256);
    const ig = @divExact(inter, 256);

    const inds_large = try zeroArray(&[_]c_int{pairs_large}, .uint32, st);
    defer _ = mlx.mlx_array_free(inds_large);
    var rt_large = try moeRouteTilesB256Bm(inds_large, pairs_large, e_full, topk, bm_tile, st);
    defer rt_large.deinit();

    const inds_small = try zeroArray(&[_]c_int{pairs_small}, .uint32, st);
    defer _ = mlx.mlx_array_free(inds_small);
    var rt_small = try moeRouteTilesB256Bm(inds_small, pairs_small, e_full, topk, bm_tile, st);
    defer rt_small.deinit();

    const xq = try zeroArray(&[_]c_int{ m_small, k_dim }, .int8, st);
    defer _ = mlx.mlx_array_free(xq);
    const xs = try zeroArray(&[_]c_int{ kg, m_small }, .float32, st);
    defer _ = mlx.mlx_array_free(xs);
    const w_gu = try zeroArray(&[_]c_int{ e_dummy, 2 * inter, k_dim }, .int8, st);
    defer _ = mlx.mlx_array_free(w_gu);
    const ws_gu = try zeroArray(&[_]c_int{ e_dummy, 2 * inter, kg }, .float32, st);
    defer _ = mlx.mlx_array_free(ws_gu);
    const w_dn = try zeroArray(&[_]c_int{ e_dummy, k_dim, inter }, .int8, st);
    defer _ = mlx.mlx_array_free(w_dn);
    const ws_dn = try zeroArray(&[_]c_int{ e_dummy, k_dim, ig }, .float32, st);
    defer _ = mlx.mlx_array_free(ws_dn);
    const scores = try zeroArray(&[_]c_int{ m_small, topk }, .bfloat16, st);
    defer _ = mlx.mlx_array_free(scores);
    const sh_down = try zeroArray(&[_]c_int{ m_small, k_dim }, .bfloat16, st);
    defer _ = mlx.mlx_array_free(sh_down);
    const gate_1d = try zeroArray(&[_]c_int{m_small}, .bfloat16, st);
    defer _ = mlx.mlx_array_free(gate_1d);

    var qa_m20 = try coopGemmStage1SwigluQuantB256BmOpts(
        xq,
        w_gu,
        xs,
        ws_gu,
        rt_small.tiles,
        rt_small.count,
        rt_small.rmap,
        pairs_small,
        rt_small.max_tiles,
        inter,
        k_dim,
        true,
        bm_tile,
        .{ .split_override = false, .pre_override = true },
        st,
    );
    defer qa_m20.deinit();

    const split_env = parseEnvInt("TNX_MOE_S1_SPLIT", -1);
    const rq_fast_pre = parseEnvInt("TNX_MOE_RQ_FAST", 0) != 0;
    const want_split = (bm_tile >= 64) and (if (split_env >= 0) (split_env != 0) else (expertPersistEnabled() and (parseEnvInt("TNX_MOE_S1_SPLIT_PERSIST", 1) != 0)));
    var qa_m25: ?QuantI8 = if (want_split or (bm_tile >= 64 and rq_fast_pre))
        try coopGemmStage1SwigluQuantB256BmOpts(
            xq,
            w_gu,
            xs,
            ws_gu,
            rt_small.tiles,
            rt_small.count,
            rt_small.rmap,
            pairs_small,
            rt_small.max_tiles,
            inter,
            k_dim,
            true,
            bm_tile,
            .{ .split_override = true, .pre_override = true },
            st,
        )
    else
        null;
    defer if (qa_m25) |*q25| q25.deinit();

    const want_direct_fused = (bm_tile == 64) and s1DirectFusedEnabled();
    var qa_df: ?QuantI8 = if (want_direct_fused)
        try coopGemmStage1SwigluQuantB256BmOpts(
            xq,
            w_gu,
            xs,
            ws_gu,
            rt_small.tiles,
            rt_small.count,
            rt_small.rmap,
            pairs_small,
            rt_small.max_tiles,
            inter,
            k_dim,
            true,
            bm_tile,
            .{},
            st,
        )
    else
        null;
    defer if (qa_df) |*qdf| qdf.deinit();

    // Force BOTH BM=64 and BM=32 for Stage-2 regardless of TNX_MOE_S2_BM_MIN_PAIRS.
    const y_s2_bm64 = try coopGemmStage2ScatterB256BmImpl(
        qa_m20.q,
        w_dn,
        qa_m20.s,
        ws_dn,
        rt_small.tiles,
        rt_small.count,
        rt_small.order,
        scores,
        null,
        null,
        pairs_small,
        rt_small.max_tiles,
        k_dim,
        inter,
        m_small,
        topk,
        .float32,
        bm_tile,
        .{ .force_bm_s2 = 64 },
        st,
    );
    defer _ = mlx.mlx_array_free(y_s2_bm64);

    const y_s2_bm32 = try coopGemmStage2ScatterB256BmImpl(
        qa_m20.q,
        w_dn,
        qa_m20.s,
        ws_dn,
        rt_small.tiles,
        rt_small.count,
        rt_small.order,
        scores,
        null,
        null,
        pairs_small,
        rt_small.max_tiles,
        k_dim,
        inter,
        m_small,
        topk,
        .float32,
        bm_tile,
        .{ .force_bm_s2 = 32 },
        st,
    );
    defer _ = mlx.mlx_array_free(y_s2_bm32);

    const y_add = try moeAddSharedGate(y_s2_bm64, sh_down, gate_1d, m_small, k_dim, .bfloat16, st);
    defer _ = mlx.mlx_array_free(y_add);

    const det_i32_pre = parseEnvInt("TNX_MOE_S2_DET_I32", 0);
    const pre_pair: c_int = if (parseEnvInt("TNX_MOE_S2_PAIR", -1) == 2) 2 else 1;
    var y_s2_bm64_sh: mlx.mlx_array = .{ .ctx = null };
    defer if (y_s2_bm64_sh.ctx != null) {
        _ = mlx.mlx_array_free(y_s2_bm64_sh);
    };
    if (det_i32_pre == 1 or det_i32_pre == 2 or det_i32_pre == 4 or det_i32_pre == 5) {
        y_s2_bm64_sh = try coopGemmStage2ScatterB256BmImpl(
            qa_m20.q,
            w_dn,
            qa_m20.s,
            ws_dn,
            rt_small.tiles,
            rt_small.count,
            rt_small.order,
            scores,
            sh_down,
            gate_1d,
            pairs_small,
            rt_small.max_tiles,
            k_dim,
            inter,
            m_small,
            topk,
            .bfloat16,
            bm_tile,
            .{ .force_bm_s2 = 64, .force_pair_n = pre_pair },
            st,
        );
    }

    // Prewarm shared-expert S>=2048 gemmI8Block PSO and fused shared Stage-1.
    const m_sh: c_int = 32;
    const xq_sh = try zeroArray(&[_]c_int{ m_sh, k_dim }, .int8, st);
    defer _ = mlx.mlx_array_free(xq_sh);
    const xs_sh = try zeroArray(&[_]c_int{ kg, m_sh }, .float32, st);
    defer _ = mlx.mlx_array_free(xs_sh);
    const w_sgu = try zeroArray(&[_]c_int{ 2 * inter, k_dim }, .int8, st);
    defer _ = mlx.mlx_array_free(w_sgu);
    const ws_sgu = try zeroArray(&[_]c_int{ kg, 2 * inter }, .float32, st);
    defer _ = mlx.mlx_array_free(ws_sgu);
    var qa_sh = try gemmI8BlockSwigluQuant(xq_sh, w_sgu, xs_sh, ws_sgu, st);
    defer qa_sh.deinit();

    const w_sdn = try zeroArray(&[_]c_int{ k_dim, inter }, .int8, st);
    defer _ = mlx.mlx_array_free(w_sdn);
    const ws_sdn = try zeroArray(&[_]c_int{ ig, k_dim }, .float32, st);
    defer _ = mlx.mlx_array_free(ws_sdn);
    var y_sdn: mlx.mlx_array = .{ .ctx = null };
    defer if (y_sdn.ctx != null) {
        _ = mlx.mlx_array_free(y_sdn);
    };
    var y_sdn_17k: mlx.mlx_array = .{ .ctx = null };
    defer if (y_sdn_17k.ctx != null) {
        _ = mlx.mlx_array_free(y_sdn_17k);
    };
    if (bf64.Format.hint8(@intCast(inter))) |fmt_i| {
        const cfg_sdn_8k = root.blockConfigFor(fmt_i, 8192, k_dim, inter);
        if (cfg_sdn_8k) |cfg_sdn| {
            y_sdn = try root.gemmI8Block(qa_sh.q, w_sdn, qa_sh.s, ws_sdn, cfg_sdn, .bfloat16, st);
        }
        if (root.blockConfigFor(fmt_i, 17724, k_dim, inter)) |cfg_sdn_17k| {
            const same = if (cfg_sdn_8k) |c8| std.meta.eql(c8, cfg_sdn_17k) else false;
            if (!same) {
                y_sdn_17k = try root.gemmI8Block(qa_sh.q, w_sdn, qa_sh.s, ws_sdn, cfg_sdn_17k, .bfloat16, st);
            }
        }
    }

    // On for a value starting with '1', as the plugin reads it (qwen4_hint8 `moeRouterI8Enabled`).
    const router_i8_env = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_ROUTER_I8")) |raw| raw[0] == '1' else false;
    var router_i8_out: ?RouterTopKGateOut = null;
    defer if (router_i8_out) |*ro| ro.deinit();
    if (router_i8_env) {
        const wr_q = try zeroArray(&[_]c_int{ e_full, k_dim }, .int8, st);
        defer _ = mlx.mlx_array_free(wr_q);
        const wr_s = try zeroArray(&[_]c_int{ kg, e_full }, .float32, st);
        defer _ = mlx.mlx_array_free(wr_s);
        const wsg_rot = try zeroArray(&[_]c_int{k_dim}, .float32, st);
        defer _ = mlx.mlx_array_free(wsg_rot);
        router_i8_out = try moeRouterTopKGatePrefillI8(xq, xs, wr_q, wr_s, wsg_rot, topk, .bfloat16, st);
    }

    // The plugin runs the fused shared Stage-1 only for a value starting with '1' (qwen4_hint8 `sharedS1FusedEnabled`),
    // so unset or any other value prewarms the unfused shared GEMM it runs instead.
    const shared_s1_fused_off = if (std.c.getenv("MLX_SERVE_QWEN4_SHARED_S1_FUSED")) |raw| raw[0] != '1' else true;
    var y_sgu_8k: mlx.mlx_array = .{ .ctx = null };
    defer if (y_sgu_8k.ctx != null) {
        _ = mlx.mlx_array_free(y_sgu_8k);
    };
    var y_sgu_16k: mlx.mlx_array = .{ .ctx = null };
    defer if (y_sgu_16k.ctx != null) {
        _ = mlx.mlx_array_free(y_sgu_16k);
    };
    var qa_swq_pre: ?QuantI8 = null;
    defer if (qa_swq_pre) |*qsp| qsp.deinit();
    if (shared_s1_fused_off) {
        if (bf64.Format.hint8(@intCast(k_dim))) |fmt_k| {
            const cfg_sgu_8k = root.blockConfigFor(fmt_k, 8192, 2 * inter, k_dim);
            if (cfg_sgu_8k) |c8| {
                y_sgu_8k = try root.gemmI8Block(xq_sh, w_sgu, xs_sh, ws_sgu, c8, .bfloat16, st);
            }
            if (root.blockConfigFor(fmt_k, 17724, 2 * inter, k_dim)) |c17| {
                const same = if (cfg_sgu_8k) |c8| std.meta.eql(c8, c17) else false;
                if (!same) {
                    y_sgu_16k = try root.gemmI8Block(xq_sh, w_sgu, xs_sh, ws_sgu, c17, .bfloat16, st);
                }
            }
        }
        if (bf64.Format.hint8(@intCast(inter))) |fmt_i_swq| {
            const y1_swq_pre = try zeroArray(&[_]c_int{ 1024, 2 * inter }, .bfloat16, st);
            defer _ = mlx.mlx_array_free(y1_swq_pre);
            qa_swq_pre = try swigluQuantHint8(y1_swq_pre, fmt_i_swq, st);
        }
    }

    var ev_buf: [28]mlx.mlx_array = undefined;
    var ev_n: usize = 0;
    const cand = [_]mlx.mlx_array{
        rt_large.tiles,
        rt_large.count,
        rt_large.rmap,
        rt_large.order,
        qa_m20.q,
        qa_m20.s,
        y_s2_bm64,
        y_s2_bm32,
        y_add,
        y_s2_bm64_sh,
        qa_sh.q,
        qa_sh.s,
        y_sdn,
        y_sdn_17k,
        y_sgu_8k,
        y_sgu_16k,
    };
    for (cand) |arr_i| {
        if (arr_i.ctx != null) {
            ev_buf[ev_n] = arr_i;
            ev_n += 1;
        }
    }
    if (qa_df) |qdf| {
        if (qdf.q.ctx != null) {
            ev_buf[ev_n] = qdf.q;
            ev_buf[ev_n + 1] = qdf.s;
            ev_n += 2;
        }
    }
    if (router_i8_out) |ro| {
        ev_buf[ev_n] = ro.inds_u32;
        ev_buf[ev_n + 1] = ro.scores;
        ev_buf[ev_n + 2] = ro.sg_logit;
        ev_n += 3;
    }
    if (qa_swq_pre) |qsp| {
        ev_buf[ev_n] = qsp.q;
        ev_buf[ev_n + 1] = qsp.s;
        ev_n += 2;
    }
    if (qa_m25) |q25| {
        if (q25.q.ctx != null) {
            try evalSlice(&[_]mlx.mlx_array{ q25.q, q25.s });
        }
    }
    if (ev_n > 0) try evalSlice(ev_buf[0..ev_n]);
}

// ── Parity tests against unfused `hint8_moe` + `quantizeI8` reference ──

fn fillNormalBuf(buf: []f32, seed: u64, round_bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*slot_p| {
        const val = rng.floatNorm(f32);
        slot_p.* = if (round_bf16) host.bf16Value(host.bf16Bits(val)) else val;
    }
}

fn fillRouting(inds_buf: []u32, scores_buf: []f32, m_rows: usize, topk: usize, n_exp: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..m_rows) |tok| {
        var sum_w: f32 = 0.0;
        for (0..topk) |t_idx| {
            // Distinct experts per token via strided coprime step + random offset.
            const base_ex = (tok * 5 + t_idx * 3 + rng.uintLessThan(usize, n_exp)) % n_exp;
            var picked = base_ex;
            while (true) {
                var dup = false;
                for (0..t_idx) |prev_t| {
                    if (inds_buf[tok * topk + prev_t] == @as(u32, @intCast(picked))) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) break;
                picked = (picked + 1) % n_exp;
            }
            inds_buf[tok * topk + t_idx] = @intCast(picked);
            const wt = 0.2 + rng.float(f32);
            scores_buf[tok * topk + t_idx] = wt;
            sum_w += wt;
        }
        for (0..topk) |t_idx| {
            scores_buf[tok * topk + t_idx] /= sum_w;
        }
    }
}

fn relL2Slice(got_v: []const f64, ref_v: []const f64) f64 {
    var e2: f64 = 0.0;
    var r2: f64 = 0.0;
    for (got_v, ref_v) |gv, rv| {
        const dv = gv - rv;
        e2 += dv * dv;
        r2 += rv * rv;
    }
    return if (r2 > 0.0) @sqrt(e2 / r2) else @sqrt(e2);
}

fn readInt8AsI32(arr: mlx.mlx_array, count: usize, st: mlx.mlx_stream) ![]i32 {
    const alloc = std.heap.c_allocator;
    var i32_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(i32_arr);
    try mlx.check(mlx.mlx_astype(&i32_arr, arr, .int32, st));
    try mlx.check(mlx.mlx_array_eval(i32_arr));
    const ptr = mlx.mlx_array_data_int32(i32_arr) orelse return error.NoHostData;
    return try alloc.dupe(i32, ptr[0..count]);
}

const MoeWeightSet = struct {
    w_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,

    fn deinit(self: *MoeWeightSet) void {
        _ = mlx.mlx_array_free(self.w_gu);
        _ = mlx.mlx_array_free(self.ws_gu);
        _ = mlx.mlx_array_free(self.w_dn);
        _ = mlx.mlx_array_free(self.ws_dn);
    }
};

fn makeRandomMoeWeights(n_exp: usize, k_dim: usize, inter: usize, seed: u64) !MoeWeightSet {
    const alloc = std.heap.c_allocator;
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    const gu_q = try alloc.alloc(i8, n_exp * 2 * inter * k_dim);
    defer alloc.free(gu_q);
    const gu_nb = @divExact(k_dim, 256);
    const gu_s = try alloc.alloc(f32, n_exp * 2 * inter * gu_nb);
    defer alloc.free(gu_s);
    for (gu_q) |*q_p| q_p.* = rng.intRangeAtMost(i8, -127, 127);
    for (gu_s) |*s_p| s_p.* = (0.5 + rng.float(f32)) / 256.0;

    const dn_q = try alloc.alloc(i8, n_exp * k_dim * inter);
    defer alloc.free(dn_q);
    const dn_nb = @divExact(inter, 256);
    const dn_s = try alloc.alloc(f32, n_exp * k_dim * dn_nb);
    defer alloc.free(dn_s);
    for (dn_q) |*q_p| q_p.* = rng.intRangeAtMost(i8, -127, 127);
    for (dn_s) |*s_p| s_p.* = (0.5 + rng.float(f32)) / 256.0;

    const w_gu = mlx.mlx_array_new_data(gu_q.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim) }, 3, .int8);
    errdefer _ = mlx.mlx_array_free(w_gu);
    const ws_gu = mlx.mlx_array_new_data(gu_s.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(gu_nb) }, 3, .float32);
    errdefer _ = mlx.mlx_array_free(ws_gu);
    const w_dn = mlx.mlx_array_new_data(dn_q.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter) }, 3, .int8);
    errdefer _ = mlx.mlx_array_free(w_dn);
    const ws_dn = mlx.mlx_array_new_data(dn_s.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(dn_nb) }, 3, .float32);
    return .{ .w_gu = w_gu, .ws_gu = ws_gu, .w_dn = w_dn, .ws_dn = ws_dn };
}

fn checkDecodeParity(m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, out_dt: mlx.mlx_dtype, seed: u64, st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const total_pairs = m_rows * topk;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, seed);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 17, false);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, seed + 29);

    const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, st);
    defer _ = mlx.mlx_array_free(x_rot);
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    // Fused decode path
    const act_rot_fused = try moeGemvStage1SwigluRot(
        x_rot,
        weights.w_gu,
        weights.ws_gu,
        inds_arr,
        @intCast(m_rows),
        @intCast(k_dim),
        @intCast(inter),
        @intCast(topk),
        st,
    );
    defer _ = mlx.mlx_array_free(act_rot_fused);

    const y_fused = try moeGemvStage2WeightedSum(
        act_rot_fused,
        weights.w_dn,
        weights.ws_dn,
        inds_arr,
        scores_arr,
        @intCast(m_rows),
        @intCast(k_dim),
        @intCast(inter),
        @intCast(topk),
        out_dt,
        st,
    );
    defer _ = mlx.mlx_array_free(y_fused);
    try mlx.check(mlx.mlx_array_eval(y_fused));

    // Unfused reference path using hint8_moe.moeGemvB256 + MLX ops + hint8_gemv.rotateHint8
    const y1_ref = try hint8_moe.moeGemvB256(
        x_rot,
        weights.w_gu,
        weights.ws_gu,
        inds_arr,
        @intCast(total_pairs),
        @intCast(2 * inter),
        @intCast(k_dim),
        @intCast(topk),
        true,
        .float32,
        st,
    );
    defer _ = mlx.mlx_array_free(y1_ref);

    var gate_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sl);
    var up_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up_sl);
    const g_start = [_]c_int{ 0, 0 };
    const g_stop = [_]c_int{ @intCast(total_pairs), @intCast(inter) };
    const u_start = [_]c_int{ 0, @intCast(inter) };
    const u_stop = [_]c_int{ @intCast(total_pairs), @intCast(2 * inter) };
    const strides_2 = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&gate_sl, y1_ref, &g_start, 2, &g_stop, 2, &strides_2, 2, st));
    try mlx.check(mlx.mlx_slice(&up_sl, y1_ref, &u_start, 2, &u_stop, 2, &strides_2, 2, st));

    var sig_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig_g);
    try mlx.check(mlx.mlx_sigmoid(&sig_g, gate_sl, st));
    var silu_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu_g);
    try mlx.check(mlx.mlx_multiply(&silu_g, gate_sl, sig_g, st));
    var act_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_ref);
    try mlx.check(mlx.mlx_multiply(&act_ref, silu_g, up_sl, st));

    const act_rot_ref = try hint8_gemv.rotateHint8(act_ref, 256, .float32, st);
    defer _ = mlx.mlx_array_free(act_rot_ref);

    const y2_ref = try hint8_moe.moeGemvB256(
        act_rot_ref,
        weights.w_dn,
        weights.ws_dn,
        inds_arr,
        @intCast(total_pairs),
        @intCast(k_dim),
        @intCast(inter),
        @intCast(topk),
        false,
        .float32,
        st,
    );
    defer _ = mlx.mlx_array_free(y2_ref);

    var y2_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y2_3d);
    try mlx.check(mlx.mlx_reshape(&y2_3d, y2_ref, &[_]c_int{ @intCast(m_rows), @intCast(topk), @intCast(k_dim) }, 3, st));
    var sc_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_3d);
    try mlx.check(mlx.mlx_reshape(&sc_3d, scores_arr, &[_]c_int{ @intCast(m_rows), @intCast(topk), 1 }, 3, st));
    var prod_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod_3d);
    try mlx.check(mlx.mlx_multiply(&prod_3d, y2_3d, sc_3d, st));
    var sum_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_f32);
    try mlx.check(mlx.mlx_sum_axis(&sum_f32, prod_3d, 1, false, st));
    var y_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref);
    try mlx.check(mlx.mlx_astype(&y_ref, sum_f32, out_dt, st));
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const n_out = m_rows * k_dim;
    const got_v = try alloc.alloc(f64, n_out);
    defer alloc.free(got_v);
    const ref_v = try alloc.alloc(f64, n_out);
    defer alloc.free(ref_v);
    for (0..n_out) |idx| {
        got_v[idx] = arrays.outAt(y_fused, out_dt, idx);
        ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }
    const diff_l2 = relL2Slice(got_v, ref_v);
    const lim: f64 = if (out_dt == .float32) 1e-5 else 5e-3;
    const pass = diff_l2 <= lim;
    if (!pass) {
        std.debug.print("hint8_moe_fused decode M={d} K={d} inter={d} out={d}: rel_l2={e:.3} -> FAIL\n", .{
            m_rows, k_dim, inter, @backingInt(out_dt), diff_l2,
        });
    }
    return pass;
}

const BuiltTiles = struct {
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    rmap: mlx.mlx_array,
    max_tiles: c_int,

    fn deinit(self: *BuiltTiles) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.tcount);
        _ = mlx.mlx_array_free(self.order);
        _ = mlx.mlx_array_free(self.rmap);
    }
};

fn buildSortedTiles(inds_buf: []const u32, m_rows: usize, topk: usize, n_exp: usize) !BuiltTiles {
    return buildSortedTilesBm(inds_buf, m_rows, topk, n_exp, 64);
}

fn buildSortedTilesBm(inds_buf: []const u32, m_rows: usize, topk: usize, n_exp: usize, bm_tile: usize) !BuiltTiles {
    const alloc = std.heap.c_allocator;
    const total_pairs = inds_buf.len;

    const counts = try alloc.alloc(usize, n_exp);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds_buf) |ex_id| counts[ex_id] += 1;

    const sorted_ex = try alloc.alloc(usize, n_exp);
    defer alloc.free(sorted_ex);
    for (0..n_exp) |ex_i| sorted_ex[ex_i] = ex_i;
    std.mem.sort(usize, sorted_ex, counts, struct {
        fn lessThan(cnts: []const usize, a: usize, b: usize) bool {
            if (cnts[a] != cnts[b]) return cnts[a] > cnts[b];
            return a < b;
        }
    }.lessThan);

    const offsets = try alloc.alloc(usize, n_exp);
    defer alloc.free(offsets);
    var cur: usize = 0;
    for (sorted_ex) |ex_i| {
        offsets[ex_i] = cur;
        cur += counts[ex_i];
    }

    const order_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(order_buf);
    const rmap_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(rmap_buf);

    const fill_pos = try alloc.dupe(usize, offsets);
    defer alloc.free(fill_pos);
    for (inds_buf, 0..) |ex_id, orig_pair| {
        const dst = fill_pos[ex_id];
        fill_pos[ex_id] += 1;
        order_buf[dst] = @intCast(orig_pair);
        rmap_buf[dst] = @intCast(orig_pair / topk);
    }
    _ = m_rows;

    // Pack BM tiles per expert (heavy experts emitted first)
    var tile_count: usize = 0;
    for (counts) |cnt| {
        tile_count += (cnt + bm_tile - 1) / bm_tile;
    }
    const tiles_buf = try alloc.alloc(u32, tile_count * 4);
    defer alloc.free(tiles_buf);
    var ti: usize = 0;
    for (sorted_ex) |ex_i| {
        const cnt = counts[ex_i];
        var off: usize = 0;
        while (off < cnt) : (off += bm_tile) {
            const rows_in_tile = @min(bm_tile, cnt - off);
            tiles_buf[ti * 4 + 0] = @intCast(offsets[ex_i] + off);
            tiles_buf[ti * 4 + 1] = @intCast(ex_i);
            tiles_buf[ti * 4 + 2] = @intCast(rows_in_tile);
            tiles_buf[ti * 4 + 3] = 0;
            ti += 1;
        }
    }
    const tc_val = [_]u32{@intCast(tile_count)};

    const tiles_arr = mlx.mlx_array_new_data(tiles_buf.ptr, &[_]c_int{ @intCast(tile_count), 4 }, 2, .uint32);
    errdefer _ = mlx.mlx_array_free(tiles_arr);
    const tcount_arr = mlx.mlx_array_new_data(&tc_val, &[_]c_int{1}, 1, .uint32);
    errdefer _ = mlx.mlx_array_free(tcount_arr);
    const order_arr = mlx.mlx_array_new_data(order_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    errdefer _ = mlx.mlx_array_free(order_arr);
    const rmap_arr = mlx.mlx_array_new_data(rmap_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    return .{
        .tiles = tiles_arr,
        .tcount = tcount_arr,
        .order = order_arr,
        .rmap = rmap_arr,
        .max_tiles = @intCast(tile_count),
    };
}

fn checkPrefillParity(m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, out_dt: mlx.mlx_dtype, seed: u64, st: mlx.mlx_stream) !bool {
    return checkPrefillParityBm(m_rows, n_exp, k_dim, inter, topk, 64, out_dt, seed, st);
}

fn checkPrefillParityBm(m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, bm_tile: c_int, out_dt: mlx.mlx_dtype, seed: u64, st: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;
    const total_pairs = m_rows * topk;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, seed);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 13, true);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, seed + 41);

    var bt = try buildSortedTilesBm(inds_buf, m_rows, topk, n_exp, 64);
    defer bt.deinit();
    var bt_bm = if (bm_tile == 64) bt else try buildSortedTilesBm(inds_buf, m_rows, topk, n_exp, @intCast(bm_tile));
    defer if (bm_tile != 64) bt_bm.deinit();

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

    const fmt_k = bf64.Format.hint8(k_dim).?;
    var xq_in = try root.quantizeI8(x_bf16, fmt_k, .x, st);
    defer xq_in.deinit();

    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    // 1. Fused Stage-1 + Fused Stage-2 Scatter
    var st1_fused = try coopGemmStage1SwigluQuantB256Bm(
        xq_in.q,
        weights.w_gu,
        xq_in.s,
        weights.ws_gu,
        bt_bm.tiles,
        bt_bm.tcount,
        bt_bm.rmap,
        @intCast(total_pairs),
        bt_bm.max_tiles,
        @intCast(inter),
        @intCast(k_dim),
        true,
        bm_tile,
        st,
    );
    defer st1_fused.deinit();

    const y_fused = try coopGemmStage2ScatterB256Bm(
        st1_fused.q,
        weights.w_dn,
        st1_fused.s,
        weights.ws_dn,
        bt_bm.tiles,
        bt_bm.tcount,
        bt_bm.order,
        scores_arr,
        @intCast(total_pairs),
        bt_bm.max_tiles,
        @intCast(k_dim),
        @intCast(inter),
        @intCast(m_rows),
        @intCast(topk),
        out_dt,
        bm_tile,
        st,
    );
    defer _ = mlx.mlx_array_free(y_fused);
    try mlx.check(mlx.mlx_array_eval(y_fused));

    // 2. Unfused Stage-1 (`hint8_moe.coopGemmB256` -> f32) + `swigluQuantHint8` + unfused Stage-2 + MLX scatter
    const y1_unfused = try hint8_moe.coopGemmB256(
        xq_in.q,
        weights.w_gu,
        xq_in.s,
        weights.ws_gu,
        bt.tiles,
        bt.tcount,
        bt.rmap,
        @intCast(total_pairs),
        bt.max_tiles,
        @intCast(2 * inter),
        @intCast(k_dim),
        true,
        .float32,
        st,
    );
    defer _ = mlx.mlx_array_free(y1_unfused);

    const fmt_i = bf64.Format.hint8(inter).?;
    var st1_swq = try swigluQuantHint8(y1_unfused, fmt_i, st);
    defer st1_swq.deinit();

    // Check bit-exact parity of st1_fused vs st1_swq AND quantizeI8(silu(gate)*up)!
    var gate_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sl);
    var up_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up_sl);
    const strides_2 = [_]c_int{ 1, 1 };
    try mlx.check(mlx.mlx_slice(&gate_sl, y1_unfused, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(total_pairs), @intCast(inter) }, 2, &strides_2, 2, st));
    try mlx.check(mlx.mlx_slice(&up_sl, y1_unfused, &[_]c_int{ 0, @intCast(inter) }, 2, &[_]c_int{ @intCast(total_pairs), @intCast(2 * inter) }, 2, &strides_2, 2, st));
    var sig_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig_g);
    try mlx.check(mlx.mlx_sigmoid(&sig_g, gate_sl, st));
    var silu_g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu_g);
    try mlx.check(mlx.mlx_multiply(&silu_g, gate_sl, sig_g, st));
    var sw_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sw_ref);
    try mlx.check(mlx.mlx_multiply(&sw_ref, silu_g, up_sl, st));

    var st1_ref_q = try root.quantizeI8(sw_ref, fmt_i, .x, st);
    defer st1_ref_q.deinit();

    try mlx.check(mlx.mlx_array_eval(st1_fused.q));
    try mlx.check(mlx.mlx_array_eval(st1_fused.s));
    try mlx.check(mlx.mlx_array_eval(st1_swq.q));
    try mlx.check(mlx.mlx_array_eval(st1_swq.s));
    try mlx.check(mlx.mlx_array_eval(st1_ref_q.q));
    try mlx.check(mlx.mlx_array_eval(st1_ref_q.s));

    // Verify Stage-1 quantized codes & scales match quantizeI8(silu(gate)*up)
    const nb_i = @divExact(inter, 256);
    const st1_fq = try readInt8AsI32(st1_fused.q, total_pairs * inter, st);
    defer alloc.free(st1_fq);
    const st1_sq = try readInt8AsI32(st1_swq.q, total_pairs * inter, st);
    defer alloc.free(st1_sq);
    const st1_rq = try readInt8AsI32(st1_ref_q.q, total_pairs * inter, st);
    defer alloc.free(st1_rq);
    const st1_fs = (mlx.mlx_array_data_float32(st1_fused.s) orelse return error.NoHostData)[0 .. total_pairs * nb_i];
    const st1_ss = (mlx.mlx_array_data_float32(st1_swq.s) orelse return error.NoHostData)[0 .. total_pairs * nb_i];
    const st1_rs = (mlx.mlx_array_data_float32(st1_ref_q.s) orelse return error.NoHostData)[0 .. total_pairs * nb_i];
    var swq_q_bad: usize = 0;
    for (st1_sq, st1_rq) |a_q, b_q| {
        if (@abs(a_q - b_q) > 1) swq_q_bad += 1;
    }
    var fused_q_bad: usize = 0;
    for (st1_fq, st1_rq) |a_q, b_q| {
        if (@abs(a_q - b_q) > 1) fused_q_bad += 1;
    }
    var swq_s_bad: usize = 0;
    for (st1_ss, st1_rs) |a_s, b_s| {
        if (@abs(a_s - b_s) > 1e-6 * @max(@abs(b_s), 1.0)) swq_s_bad += 1;
    }
    var fused_s_bad: usize = 0;
    for (st1_fs, st1_rs) |a_s, b_s| {
        if (@abs(a_s - b_s) > 1e-3 * @max(@abs(b_s), 1.0)) fused_s_bad += 1;
    }

    // Unfused Stage-2 using st1_ref_q
    const y2_unfused = try hint8_moe.coopGemmB256(
        st1_ref_q.q,
        weights.w_dn,
        st1_ref_q.s,
        weights.ws_dn,
        bt.tiles,
        bt.tcount,
        bt.rmap,
        @intCast(total_pairs),
        bt.max_tiles,
        @intCast(k_dim),
        @intCast(inter),
        false,
        .float32,
        st,
    );
    defer _ = mlx.mlx_array_free(y2_unfused);

    var inv_order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv_order);
    try mlx.check(mlx.mlx_argsort_axis(&inv_order, bt.order, 0, st));
    var d_tok = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_tok);
    try mlx.check(mlx.mlx_take_axis(&d_tok, y2_unfused, inv_order, 0, st));
    var d_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d_3d);
    try mlx.check(mlx.mlx_reshape(&d_3d, d_tok, &[_]c_int{ @intCast(m_rows), @intCast(topk), @intCast(k_dim) }, 3, st));
    var sc_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_3d);
    try mlx.check(mlx.mlx_reshape(&sc_3d, scores_arr, &[_]c_int{ @intCast(m_rows), @intCast(topk), 1 }, 3, st));
    var prod_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod_3d);
    try mlx.check(mlx.mlx_multiply(&prod_3d, d_3d, sc_3d, st));
    var sum_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum_f32);
    try mlx.check(mlx.mlx_sum_axis(&sum_f32, prod_3d, 1, false, st));
    var y_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref);
    try mlx.check(mlx.mlx_astype(&y_ref, sum_f32, out_dt, st));
    try mlx.check(mlx.mlx_array_eval(y_ref));

    // Also verify `coopGemmStage2ScatterB256` directly on `st1_swq` vs `y_ref`
    const y_swq_sc = try coopGemmStage2ScatterB256(
        st1_swq.q,
        weights.w_dn,
        st1_swq.s,
        weights.ws_dn,
        bt.tiles,
        bt.tcount,
        bt.order,
        scores_arr,
        @intCast(total_pairs),
        bt.max_tiles,
        @intCast(k_dim),
        @intCast(inter),
        @intCast(m_rows),
        @intCast(topk),
        out_dt,
        st,
    );
    defer _ = mlx.mlx_array_free(y_swq_sc);
    try mlx.check(mlx.mlx_array_eval(y_swq_sc));

    const n_out = m_rows * k_dim;
    const fused_v = try alloc.alloc(f64, n_out);
    defer alloc.free(fused_v);
    const swq_v = try alloc.alloc(f64, n_out);
    defer alloc.free(swq_v);
    const ref_v = try alloc.alloc(f64, n_out);
    defer alloc.free(ref_v);
    for (0..n_out) |idx| {
        fused_v[idx] = arrays.outAt(y_fused, out_dt, idx);
        swq_v[idx] = arrays.outAt(y_swq_sc, out_dt, idx);
        ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }

    const fused_l2 = relL2Slice(fused_v, ref_v);
    const swq_l2 = relL2Slice(swq_v, ref_v);
    var dot_f: f64 = 0.0;
    var na_f: f64 = 0.0;
    var nb_f: f64 = 0.0;
    for (fused_v, ref_v) |gv, rv| {
        dot_f += gv * rv;
        na_f += gv * gv;
        nb_f += rv * rv;
    }
    const fused_cos = dot_f / (@sqrt(na_f * nb_f) + 1e-30);
    const lim: f64 = if (out_dt == .float32) 2e-4 else 5e-3;
    const pass = fused_l2 <= lim and swq_l2 <= lim and fused_cos >= 0.99999 and swq_q_bad == 0 and swq_s_bad == 0 and fused_q_bad == 0 and fused_s_bad == 0;
    if (!pass) {
        std.debug.print(
            "hint8_moe_fused prefill M={d} BM={d} K={d} inter={d} out={d}: fused_l2={e:.3} cos={d:.6} swq_l2={e:.3} swq_bad=({d},{d}) fused_bad=({d},{d}) -> FAIL\n",
            .{ m_rows, bm_tile, k_dim, inter, @backingInt(out_dt), fused_l2, fused_cos, swq_l2, swq_q_bad, swq_s_bad, fused_q_bad, fused_s_bad },
        );
    }
    return pass;
}

fn nowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

fn evalSlice(arrs: []const mlx.mlx_array) !void {
    const v = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
}

fn checkPrefillLargeCosineAndBench(st: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;
    const m_rows: usize = 8192;
    const n_exp: usize = 256;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    const total_pairs = m_rows * topk;

    // Fast GPU-generated random weights/inputs for S=8192 parity & quick bench
    var prng = std.Random.DefaultPrng.init(0x59A8192);
    const rng = prng.random();
    const gu_q_buf = try alloc.alloc(i8, n_exp * 2 * inter * k_dim);
    defer alloc.free(gu_q_buf);
    const dn_q_buf = try alloc.alloc(i8, n_exp * k_dim * inter);
    defer alloc.free(dn_q_buf);
    const gu_s_buf = try alloc.alloc(f32, n_exp * 2 * inter * (k_dim / 256));
    defer alloc.free(gu_s_buf);
    const dn_s_buf = try alloc.alloc(f32, n_exp * k_dim * (inter / 256));
    defer alloc.free(dn_s_buf);
    // Fill weights quickly with 64-bit chunks masked to [-63, 63]
    const gu_u64 = std.mem.bytesAsSlice(u64, gu_q_buf);
    for (gu_u64) |*w| w.* = rng.int(u64) & 0x3F3F3F3F3F3F3F3F;
    const dn_u64 = std.mem.bytesAsSlice(u64, dn_q_buf);
    for (dn_u64) |*w| w.* = rng.int(u64) & 0x3F3F3F3F3F3F3F3F;
    for (gu_s_buf) |*s_p| s_p.* = 0.003;
    for (dn_s_buf) |*s_p| s_p.* = 0.003;

    const w_gu = mlx.mlx_array_new_data(gu_q_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim) }, 3, .int8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ws_gu = mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);
    const w_dn = mlx.mlx_array_new_data(dn_q_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter) }, 3, .int8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ws_dn = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x9911, true);
    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    for (0..m_rows) |tok| {
        for (0..topk) |ti| {
            inds_buf[tok * topk + ti] = @intCast((tok * 19 + ti * 31) % n_exp);
            scores_buf[tok * topk + ti] = 0.125;
        }
    }
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const sc_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc_arr);
    var sc_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_bf);
    try mlx.check(mlx.mlx_astype(&sc_bf, sc_arr, .bfloat16, st));
    try mlx.check(mlx.mlx_array_eval(xq.q));
    try mlx.check(mlx.mlx_array_eval(xq.s));
    try mlx.check(mlx.mlx_array_eval(w_gu));
    try mlx.check(mlx.mlx_array_eval(w_dn));
    try mlx.check(mlx.mlx_array_eval(sc_bf));

    var ok = true;
    for ([_]c_int{ 32, 64, 128 }) |bm_t| {
        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), bm_t, st);
        defer rt.deinit();
        try mlx.check(mlx.mlx_array_eval(rt.tiles));
        try mlx.check(mlx.mlx_array_eval(rt.count));
        try mlx.check(mlx.mlx_array_eval(rt.rmap));
        try mlx.check(mlx.mlx_array_eval(rt.order));

        var qa = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, bm_t, st);
        defer qa.deinit();
        const y_fus = try coopGemmStage2ScatterB256Bm(qa.q, w_dn, qa.s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, bm_t, st);
        defer _ = mlx.mlx_array_free(y_fus);
        try mlx.check(mlx.mlx_array_eval(y_fus));

        // Compare against unfused hint8_moe + swigluQuantHint8 (only when BM=64)
        if (bm_t == 64) {
            const y1_ref = try hint8_moe.coopGemmB256(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(2 * inter), @intCast(k_dim), true, .float32, st);
            defer _ = mlx.mlx_array_free(y1_ref);
            var qa_ref = try swigluQuantHint8(y1_ref, bf64.Format.hint8(inter).?, st);
            defer qa_ref.deinit();
            const y2_ref = try hint8_moe.coopGemmB256(qa_ref.q, w_dn, qa_ref.s, ws_dn, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), false, .float32, st);
            defer _ = mlx.mlx_array_free(y2_ref);
            var inv_ord = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(inv_ord);
            try mlx.check(mlx.mlx_argsort_axis(&inv_ord, rt.order, 0, st));
            var d_tok = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_tok);
            try mlx.check(mlx.mlx_take_axis(&d_tok, y2_ref, inv_ord, 0, st));
            var d_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_3d);
            try mlx.check(mlx.mlx_reshape(&d_3d, d_tok, &[_]c_int{ @intCast(m_rows), @intCast(topk), @intCast(k_dim) }, 3, st));
            var sc_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc_3d);
            try mlx.check(mlx.mlx_reshape(&sc_3d, sc_arr, &[_]c_int{ @intCast(m_rows), @intCast(topk), 1 }, 3, st));
            var prod = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(prod);
            try mlx.check(mlx.mlx_multiply(&prod, d_3d, sc_3d, st));
            var sum_f32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum_f32);
            try mlx.check(mlx.mlx_sum_axis(&sum_f32, prod, 1, false, st));
            var y_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_ref);
            try mlx.check(mlx.mlx_astype(&y_ref, sum_f32, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(y_ref));

            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..m_rows * k_dim) |idx| {
                const gv = arrays.outAt(y_fus, .bfloat16, idx);
                const rv = arrays.outAt(y_ref, .bfloat16, idx);
                dot += gv * rv;
                na += gv * gv;
                nb += rv * rv;
            }
            const cos = dot / (@sqrt(na * nb) + 1e-30);
            if (!(cos >= 0.99999)) {
                std.debug.print("hint8_moe_fused S=8192 BM={d} cos={d:.6} -> FAIL\n", .{ bm_t, cos });
                ok = false;
            }

            // Also verify skewed hot-expert routing at S=8192 (cos >= 0.99999)
            for (0..m_rows) |tok| {
                for (0..topk) |ti| {
                    inds_buf[tok * topk + ti] = if (ti < 4) @intCast(ti) else @intCast((tok * 19 + ti * 31) % n_exp);
                }
            }
            const inds_skew = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(inds_skew);
            var rt_sk = try moeRouteTilesB256Bm(inds_skew, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
            defer rt_sk.deinit();
            var qa_sk = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt_sk.tiles, rt_sk.count, rt_sk.rmap, @intCast(total_pairs), rt_sk.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            defer qa_sk.deinit();
            const y_sk = try coopGemmStage2ScatterB256Bm(qa_sk.q, w_dn, qa_sk.s, ws_dn, rt_sk.tiles, rt_sk.count, rt_sk.order, sc_bf, @intCast(total_pairs), rt_sk.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y_sk);
            try mlx.check(mlx.mlx_array_eval(y_sk));
            const y1_sk_ref = try hint8_moe.coopGemmB256(xq.q, w_gu, xq.s, ws_gu, rt_sk.tiles, rt_sk.count, rt_sk.rmap, @intCast(total_pairs), rt_sk.max_tiles, @intCast(2 * inter), @intCast(k_dim), true, .float32, st);
            defer _ = mlx.mlx_array_free(y1_sk_ref);
            var qa_sk_ref = try swigluQuantHint8(y1_sk_ref, bf64.Format.hint8(inter).?, st);
            defer qa_sk_ref.deinit();
            const y2_sk_ref = try hint8_moe.coopGemmB256(qa_sk_ref.q, w_dn, qa_sk_ref.s, ws_dn, rt_sk.tiles, rt_sk.count, rt_sk.rmap, @intCast(total_pairs), rt_sk.max_tiles, @intCast(k_dim), @intCast(inter), false, .float32, st);
            defer _ = mlx.mlx_array_free(y2_sk_ref);
            var inv_sk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(inv_sk);
            try mlx.check(mlx.mlx_argsort_axis(&inv_sk, rt_sk.order, 0, st));
            var d_sk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_sk);
            try mlx.check(mlx.mlx_take_axis(&d_sk, y2_sk_ref, inv_sk, 0, st));
            var d_sk_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(d_sk_3d);
            try mlx.check(mlx.mlx_reshape(&d_sk_3d, d_sk, &[_]c_int{ @intCast(m_rows), @intCast(topk), @intCast(k_dim) }, 3, st));
            var sc_sk_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc_sk_3d);
            try mlx.check(mlx.mlx_reshape(&sc_sk_3d, sc_arr, &[_]c_int{ @intCast(m_rows), @intCast(topk), 1 }, 3, st));
            var prod_sk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(prod_sk);
            try mlx.check(mlx.mlx_multiply(&prod_sk, d_sk_3d, sc_sk_3d, st));
            var sum_sk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum_sk);
            try mlx.check(mlx.mlx_sum_axis(&sum_sk, prod_sk, 1, false, st));
            var y_sk_ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_sk_ref);
            try mlx.check(mlx.mlx_astype(&y_sk_ref, sum_sk, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(y_sk_ref));
            var sdot: f64 = 0.0;
            var sna: f64 = 0.0;
            var snb: f64 = 0.0;
            for (0..m_rows * k_dim) |idx| {
                const gv = arrays.outAt(y_sk, .bfloat16, idx);
                const rv = arrays.outAt(y_sk_ref, .bfloat16, idx);
                sdot += gv * rv;
                sna += gv * gv;
                snb += rv * rv;
            }
            const cos_sk = sdot / (@sqrt(sna * snb) + 1e-30);
            if (!(cos_sk >= 0.99999)) {
                std.debug.print("hint8_moe_fused S=8192 skew cos={d:.6} -> FAIL\n", .{cos_sk});
                ok = false;
            }
            // Restore rand inds_buf for bench below
            for (0..m_rows) |tok| {
                for (0..topk) |ti| inds_buf[tok * topk + ti] = @intCast((tok * 19 + ti * 31) % n_exp);
            }
        } else {
            // Compare BM=32/128 vs BM=64 fused
            var rt64 = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
            defer rt64.deinit();
            var qa64 = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt64.tiles, rt64.count, rt64.rmap, @intCast(total_pairs), rt64.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            defer qa64.deinit();
            const y64 = try coopGemmStage2ScatterB256Bm(qa64.q, w_dn, qa64.s, ws_dn, rt64.tiles, rt64.count, rt64.order, sc_bf, @intCast(total_pairs), rt64.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y64);
            try mlx.check(mlx.mlx_array_eval(y64));
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..m_rows * k_dim) |idx| {
                const gv = arrays.outAt(y_fus, .bfloat16, idx);
                const rv = arrays.outAt(y64, .bfloat16, idx);
                dot += gv * rv;
                na += gv * gv;
                nb += rv * rv;
            }
            const cos = dot / (@sqrt(na * nb) + 1e-30);
            if (!(cos >= 0.99999)) {
                std.debug.print("hint8_moe_fused S=8192 BM={d} vs BM=64 cos={d:.6} -> FAIL\n", .{ bm_t, cos });
                ok = false;
            }
            if (bm_t == 32) {
                for (0..m_rows) |tok| {
                    for (0..topk) |ti| {
                        inds_buf[tok * topk + ti] = if (ti < 4) @intCast(ti) else @intCast((tok * 19 + ti * 31) % n_exp);
                    }
                }
                const inds_sk32 = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
                defer _ = mlx.mlx_array_free(inds_sk32);
                var rt_sk32 = try moeRouteTilesB256Bm(inds_sk32, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 32, st);
                defer rt_sk32.deinit();
                var qa_sk32 = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt_sk32.tiles, rt_sk32.count, rt_sk32.rmap, @intCast(total_pairs), rt_sk32.max_tiles, @intCast(inter), @intCast(k_dim), true, 32, st);
                defer qa_sk32.deinit();
                const y_sk32 = try coopGemmStage2ScatterB256Bm(qa_sk32.q, w_dn, qa_sk32.s, ws_dn, rt_sk32.tiles, rt_sk32.count, rt_sk32.order, sc_bf, @intCast(total_pairs), rt_sk32.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 32, st);
                defer _ = mlx.mlx_array_free(y_sk32);
                try mlx.check(mlx.mlx_array_eval(y_sk32));

                var rt_sk64 = try moeRouteTilesB256Bm(inds_sk32, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
                defer rt_sk64.deinit();
                var qa_sk64 = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt_sk64.tiles, rt_sk64.count, rt_sk64.rmap, @intCast(total_pairs), rt_sk64.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
                defer qa_sk64.deinit();
                const y_sk64 = try coopGemmStage2ScatterB256Bm(qa_sk64.q, w_dn, qa_sk64.s, ws_dn, rt_sk64.tiles, rt_sk64.count, rt_sk64.order, sc_bf, @intCast(total_pairs), rt_sk64.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
                defer _ = mlx.mlx_array_free(y_sk64);
                try mlx.check(mlx.mlx_array_eval(y_sk64));

                var sk32_dot: f64 = 0.0;
                var sk32_na: f64 = 0.0;
                var sk32_nb: f64 = 0.0;
                for (0..m_rows * k_dim) |idx| {
                    const gv = arrays.outAt(y_sk32, .bfloat16, idx);
                    const rv = arrays.outAt(y_sk64, .bfloat16, idx);
                    sk32_dot += gv * rv;
                    sk32_na += gv * gv;
                    sk32_nb += rv * rv;
                }
                const cos_sk32 = sk32_dot / (@sqrt(sk32_na * sk32_nb) + 1e-30);
                if (!(cos_sk32 >= 0.99999)) {
                    std.debug.print("hint8_moe_fused S=8192 skew BM=32 vs BM=64 cos={d:.6} -> FAIL\n", .{cos_sk32});
                    ok = false;
                }
                for (0..m_rows) |tok| {
                    for (0..topk) |ti| inds_buf[tok * topk + ti] = @intCast((tok * 19 + ti * 31) % n_exp);
                }
            }
        }

        if (std.c.getenv("TNX_MOE_BENCH") != null) {
            var q_warm = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, bm_t, st);
            try evalSlice(&[_]mlx.mlx_array{ q_warm.q, q_warm.s });
            q_warm.deinit();

            const iters: usize = 3;
            var q_tmp: [3]QuantI8 = undefined;
            var q_eval: [6]mlx.mlx_array = @splat(.{ .ctx = null });
            const t1 = nowNs();
            for (0..iters) |i| {
                q_tmp[i] = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, bm_t, st);
                q_eval[i * 2 + 0] = q_tmp[i].q;
                q_eval[i * 2 + 1] = q_tmp[i].s;
            }
            try evalSlice(&q_eval);
            const ms_s1 = @as(f64, @floatFromInt(nowNs() - t1)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| q_tmp[i].deinit();

            const o_warm = try coopGemmStage2ScatterB256Bm(qa.q, w_dn, qa.s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, bm_t, st);
            try mlx.check(mlx.mlx_array_eval(o_warm));
            _ = mlx.mlx_array_free(o_warm);

            var o_eval: [3]mlx.mlx_array = @splat(.{ .ctx = null });
            const t2 = nowNs();
            for (0..iters) |i| {
                o_eval[i] = try coopGemmStage2ScatterB256Bm(qa.q, w_dn, qa.s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, bm_t, st);
            }
            try evalSlice(&o_eval);
            const ms_s2 = @as(f64, @floatFromInt(nowNs() - t2)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (o_eval) |a| _ = mlx.mlx_array_free(a);
            const tf_s1 = (0.274877906944 / (ms_s1 / 1000.0));
            const tf_s2 = (0.137438953472 / (ms_s2 / 1000.0));
            if (bm_t == 64) {
                const sv_res = try SavedEnv.save("TNX_MOE_S1_RESIDENT");
                defer sv_res.restore();
                const sv_fast = try SavedEnv.save("TNX_MOE_S1_FAST");
                defer sv_fast.restore();
                const sv_split = try SavedEnv.save("TNX_MOE_S1_SPLIT");
                defer sv_split.restore();
                const sv_pers = try SavedEnv.save("TNX_MOE_EXPERT_PERSIST");
                defer sv_pers.restore();
                const sv_pre = try SavedEnv.save("TNX_MOE_S1_PREGATHER");
                defer sv_pre.restore();
                _ = setenv("TNX_MOE_S1_RESIDENT", "1", 1);
                _ = setenv("TNX_MOE_S1_FAST", "0", 1);
                _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
                _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
                _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);

                var q_rw = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, bm_t, st);
                try evalSlice(&[_]mlx.mlx_array{ q_rw.q, q_rw.s });
                q_rw.deinit();

                var q_rtmp: [3]QuantI8 = undefined;
                var q_reval: [6]mlx.mlx_array = @splat(.{ .ctx = null });
                const tr1 = nowNs();
                for (0..iters) |i| {
                    q_rtmp[i] = try coopGemmStage1SwigluQuantB256Bm(xq.q, w_gu, xq.s, ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, bm_t, st);
                    q_reval[i * 2 + 0] = q_rtmp[i].q;
                    q_reval[i * 2 + 1] = q_rtmp[i].s;
                }
                try evalSlice(&q_reval);
                const ms_s1_res = @as(f64, @floatFromInt(nowNs() - tr1)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
                for (0..iters) |i| q_rtmp[i].deinit();
                const tf_s1_res = (0.274877906944 / (ms_s1_res / 1000.0));
                std.debug.print("  [TNX_MOE_BENCH] S=8192 BM={d}: S1={d:.3}ms ({d:.2} TF/s) S1_RESIDENT={d:.3}ms ({d:.2} TF/s) S2={d:.3}ms ({d:.2} TF/s) sum={d:.3}ms\n", .{ bm_t, ms_s1, tf_s1, ms_s1_res, tf_s1_res, ms_s2, tf_s2, ms_s1 + ms_s2 });

                const S2NrepArm = struct { label: []const u8, tilex: [*:0]const u8, nrep: [*:0]const u8 };
                const s2_nrep_envs = [_][*:0]const u8{
                    "TNX_MOE_EXPERT_PERSIST",
                    "TNX_MOE_S2_FAST",
                    "TNX_MOE_S2_NO_ATOMIC",
                    "TNX_MOE_S2_DIRECT",
                    "TNX_MOE_S2_PAIR",
                    "TNX_MOE_S2_BM",
                    "TNX_MOE_S2_BM_MIN_PAIRS",
                    "TNX_MOE_S2_BN",
                    "TNX_MOE_S2_NSG",
                    "TNX_MOE_S2_OT_ROWS",
                    "TNX_MOE_S2_TILEX",
                    "TNX_MOE_S2_NREP",
                };
                var s2_nrep_saved: [s2_nrep_envs.len]SavedEnv = undefined;
                for (s2_nrep_envs, 0..) |nm, idx| s2_nrep_saved[idx] = try SavedEnv.save(nm);
                defer for (s2_nrep_saved) |sv| sv.restore();

                _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
                _ = setenv("TNX_MOE_S2_FAST", "0", 1);
                _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
                _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
                _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
                _ = setenv("TNX_MOE_S2_BM", "64", 1);
                _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
                _ = setenv("TNX_MOE_S2_BN", "128", 1);
                _ = setenv("TNX_MOE_S2_NSG", "8", 1);
                _ = setenv("TNX_MOE_S2_OT_ROWS", "16", 1);

                const s2_nrep_arms = [_]S2NrepArm{
                    .{ .label = "S2_TILEX=0 NREP=1", .tilex = "0", .nrep = "1" },
                    .{ .label = "S2_TILEX=1 NREP=1", .tilex = "1", .nrep = "1" },
                    .{ .label = "S2_TILEX=1 NREP=2", .tilex = "1", .nrep = "2" },
                    .{ .label = "S2_TILEX=1 NREP=4", .tilex = "1", .nrep = "4" },
                };
                for (s2_nrep_arms) |arm| {
                    _ = setenv("TNX_MOE_S2_TILEX", arm.tilex, 1);
                    _ = setenv("TNX_MOE_S2_NREP", arm.nrep, 1);
                    const s2n_w = try coopGemmStage2ScatterB256Bm(qa.q, w_dn, qa.s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
                    try mlx.check(mlx.mlx_array_eval(s2n_w));
                    _ = mlx.mlx_array_free(s2n_w);

                    var s2n_ev: [3]mlx.mlx_array = @splat(.{ .ctx = null });
                    const t_nrep = nowNs();
                    for (0..iters) |i| {
                        s2n_ev[i] = try coopGemmStage2ScatterB256Bm(qa.q, w_dn, qa.s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
                    }
                    try evalSlice(&s2n_ev);
                    const ms_nrep = @as(f64, @floatFromInt(nowNs() - t_nrep)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
                    for (s2n_ev) |a| _ = mlx.mlx_array_free(a);
                    const tf_nrep = 0.137438953472 / (ms_nrep / 1000.0);
                    std.debug.print("  [TNX_MOE_BENCH] S=8192 BM=64 {s}: {d:.3}ms ({d:.2} TF/s)\n", .{ arm.label, ms_nrep, tf_nrep });
                }
            } else {
                std.debug.print("  [TNX_MOE_BENCH] S=8192 BM={d}: S1={d:.3}ms ({d:.2} TF/s) S2={d:.3}ms ({d:.2} TF/s) sum={d:.3}ms\n", .{ bm_t, ms_s1, tf_s1, ms_s2, tf_s2, ms_s1 + ms_s2 });
            }
        }
    }

    // Also verify & benchmark dense Shared Stage-1 (gemmI8BlockSwigluQuant) at S=8192, K=2048, inter=512
    {
        var sh_wgu_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wgu_sl);
        try mlx.check(mlx.mlx_slice(&sh_wgu_sl, w_gu, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(2 * inter), @intCast(k_dim) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        var sh_wgu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wgu);
        try mlx.check(mlx.mlx_reshape(&sh_wgu, sh_wgu_sl, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, st));

        var sh_ws_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_ws_sl);
        try mlx.check(mlx.mlx_slice(&sh_ws_sl, ws_gu, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(2 * inter), @intCast(k_dim / 256) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        var sh_ws_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_ws_2d);
        try mlx.check(mlx.mlx_reshape(&sh_ws_2d, sh_ws_sl, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim / 256) }, 2, st));
        var sh_ws_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_ws_t);
        try mlx.check(mlx.mlx_transpose(&sh_ws_t, sh_ws_2d, st));
        var sh_ws = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_ws);
        try mlx.check(mlx.mlx_contiguous(&sh_ws, sh_ws_t, false, st));

        var sh_wdn_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wdn_sl);
        try mlx.check(mlx.mlx_slice(&sh_wdn_sl, w_dn, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(k_dim), @intCast(inter) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        var sh_wdn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wdn);
        try mlx.check(mlx.mlx_reshape(&sh_wdn, sh_wdn_sl, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, st));

        var sh_wsdn_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wsdn_sl);
        try mlx.check(mlx.mlx_slice(&sh_wsdn_sl, ws_dn, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(k_dim), @intCast(inter / 256) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        var sh_wsdn_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wsdn_2d);
        try mlx.check(mlx.mlx_reshape(&sh_wsdn_2d, sh_wsdn_sl, &[_]c_int{ @intCast(k_dim), @intCast(inter / 256) }, 2, st));
        var sh_wsdn_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wsdn_t);
        try mlx.check(mlx.mlx_transpose(&sh_wsdn_t, sh_wsdn_2d, st));
        var sh_wsdn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_wsdn);
        try mlx.check(mlx.mlx_contiguous(&sh_wsdn, sh_wsdn_t, false, st));

        const fmt_k = bf64.Format.hint8(k_dim).?;
        const fmt_i = bf64.Format.hint8(inter).?;
        const cfg_gu = root.blockConfigFor(fmt_k, @intCast(m_rows), @intCast(2 * inter), @intCast(k_dim)).?;
        const cfg_dn = root.blockConfigFor(fmt_i, @intCast(m_rows), @intCast(k_dim), @intCast(inter)).?;

        var q_fus = try gemmI8BlockSwigluQuant(xq.q, sh_wgu, xq.s, sh_ws, st);
        defer q_fus.deinit();
        const y_fus_sh = try root.gemmI8Block(q_fus.q, sh_wdn, q_fus.s, sh_wsdn, cfg_dn, .bfloat16, st);
        defer _ = mlx.mlx_array_free(y_fus_sh);

        const s_gu_ref = try root.gemmI8Block(xq.q, sh_wgu, xq.s, sh_ws, cfg_gu, .float32, st);
        defer _ = mlx.mlx_array_free(s_gu_ref);
        var q_ref = try swigluQuantHint8(s_gu_ref, fmt_i, st);
        defer q_ref.deinit();
        const y_ref_sh = try root.gemmI8Block(q_ref.q, sh_wdn, q_ref.s, sh_wsdn, cfg_dn, .bfloat16, st);
        defer _ = mlx.mlx_array_free(y_ref_sh);

        try evalSlice(&[_]mlx.mlx_array{ y_fus_sh, y_ref_sh });
        var sh_dot: f64 = 0.0;
        var sh_na: f64 = 0.0;
        var sh_nb: f64 = 0.0;
        for (0..m_rows * k_dim) |idx| {
            const gv = arrays.outAt(y_fus_sh, .bfloat16, idx);
            const rv = arrays.outAt(y_ref_sh, .bfloat16, idx);
            sh_dot += gv * rv;
            sh_na += gv * gv;
            sh_nb += rv * rv;
        }
        const sh_cos = sh_dot / (@sqrt(sh_na * sh_nb) + 1e-30);
        if (!(sh_cos >= 0.99999)) {
            std.debug.print("hint8_moe_fused S=8192 Shared S1 fused cos={d:.6} -> FAIL\n", .{sh_cos});
            ok = false;
        }

        if (std.c.getenv("TNX_MOE_BENCH") != null) {
            const sh_iters: usize = 6;
            for (0..2) |_| {
                var qw = try gemmI8BlockSwigluQuant(xq.q, sh_wgu, xq.s, sh_ws, st);
                try evalSlice(&[_]mlx.mlx_array{ qw.q, qw.s });
                qw.deinit();
            }
            var sh_q_tmp: [6]QuantI8 = undefined;
            var sh_q_ev: [12]mlx.mlx_array = @splat(.{ .ctx = null });
            const ts_fus = nowNs();
            for (0..sh_iters) |i| {
                sh_q_tmp[i] = try gemmI8BlockSwigluQuant(xq.q, sh_wgu, xq.s, sh_ws, st);
                sh_q_ev[i * 2 + 0] = sh_q_tmp[i].q;
                sh_q_ev[i * 2 + 1] = sh_q_tmp[i].s;
            }
            try evalSlice(&sh_q_ev);
            const ms_sh_fus = @as(f64, @floatFromInt(nowNs() - ts_fus)) / (@as(f64, @floatFromInt(sh_iters)) * 1_000_000.0);
            for (0..sh_iters) |i| sh_q_tmp[i].deinit();

            for (0..2) |_| {
                const sgu_w = try root.gemmI8Block(xq.q, sh_wgu, xq.s, sh_ws, cfg_gu, .bfloat16, st);
                defer _ = mlx.mlx_array_free(sgu_w);
                var qu_w = try swigluQuantHint8(sgu_w, fmt_i, st);
                try evalSlice(&[_]mlx.mlx_array{ qu_w.q, qu_w.s });
                qu_w.deinit();
            }
            var sh_u_tmp: [6]QuantI8 = undefined;
            var sh_u_ev: [12]mlx.mlx_array = @splat(.{ .ctx = null });
            const ts_unf = nowNs();
            for (0..sh_iters) |i| {
                const sgu_u = try root.gemmI8Block(xq.q, sh_wgu, xq.s, sh_ws, cfg_gu, .bfloat16, st);
                defer _ = mlx.mlx_array_free(sgu_u);
                sh_u_tmp[i] = try swigluQuantHint8(sgu_u, fmt_i, st);
                sh_u_ev[i * 2 + 0] = sh_u_tmp[i].q;
                sh_u_ev[i * 2 + 1] = sh_u_tmp[i].s;
            }
            try evalSlice(&sh_u_ev);
            const ms_sh_unf = @as(f64, @floatFromInt(nowNs() - ts_unf)) / (@as(f64, @floatFromInt(sh_iters)) * 1_000_000.0);
            for (0..sh_iters) |i| sh_u_tmp[i].deinit();

            const sh_sgu_flops_40l: f64 = 40.0 * 2.0 * 8192.0 * 1024.0 * 2048.0 / 1.0e12;
            const ms_fus_40l = ms_sh_fus * 40.0;
            const ms_unf_40l = ms_sh_unf * 40.0;
            std.debug.print(
                "  [TNX_MOE_BENCH] Shared S1 S=8192 [8192,2048]@[1024,2048] cos={d:.6}: fused 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s) | unfused 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
                .{ sh_cos, ms_sh_fus, ms_fus_40l, sh_sgu_flops_40l / (ms_fus_40l / 1000.0), ms_sh_unf, ms_unf_40l, sh_sgu_flops_40l / (ms_unf_40l / 1000.0) },
            );
        }

        // Dense S1 FAST (FUSED_MOE_MODE == 33) parity & S=8192 benchmark
        {
            const fast_envs = [_][*:0]const u8{
                "TNX_DENSE_S1_FAST",
                "TNX_DENSE_S1_FAST_BM",
                "TNX_DENSE_S1_FAST_NSG",
                "TNX_DENSE_S1_FAST_SGB",
                "TNX_DENSE_S1_FAST_DUAL",
                "TNX_DENSE_S1_FAST_SWZ",
            };
            var sv_f: [fast_envs.len]SavedEnv = undefined;
            for (fast_envs, 0..) |nm, idx| sv_f[idx] = try SavedEnv.save(nm);
            defer for (sv_f) |sv| sv.restore();

            _ = setenv("TNX_DENSE_S1_FAST", "1", 1);
            _ = setenv("TNX_DENSE_S1_FAST_BM", "64", 1);
            _ = setenv("TNX_DENSE_S1_FAST_NSG", "16", 1);
            _ = setenv("TNX_DENSE_S1_FAST_SGB", "4", 1);
            _ = setenv("TNX_DENSE_S1_FAST_DUAL", "1", 1);
            _ = setenv("TNX_DENSE_S1_FAST_SWZ", "3", 1);

            var q_fast_sh = try gemmI8BlockSwigluQuant(xq.q, sh_wgu, xq.s, sh_ws, st);
            defer q_fast_sh.deinit();
            const y_fast_sh = try root.gemmI8Block(q_fast_sh.q, sh_wdn, q_fast_sh.s, sh_wsdn, cfg_dn, .bfloat16, st);
            defer _ = mlx.mlx_array_free(y_fast_sh);
            try mlx.check(mlx.mlx_array_eval(y_fast_sh));
            var f_dot: f64 = 0.0;
            var f_na: f64 = 0.0;
            var f_nb: f64 = 0.0;
            for (0..m_rows * k_dim) |idx| {
                const gv = arrays.outAt(y_fast_sh, .bfloat16, idx);
                const rv = arrays.outAt(y_ref_sh, .bfloat16, idx);
                f_dot += gv * rv;
                f_na += gv * gv;
                f_nb += rv * rv;
            }
            const sh_fast_cos = f_dot / (@sqrt(f_na * f_nb) + 1e-30);
            if (!(sh_fast_cos >= 0.99999)) {
                std.debug.print("hint8_moe_fused S=8192 Shared S1 FAST cos={d:.6} -> FAIL\n", .{sh_fast_cos});
                ok = false;
            }

            if (std.c.getenv("TNX_MOE_BENCH") != null) {
                const FastArm = struct {
                    label: [*:0]const u8,
                    bm: [*:0]const u8,
                    nsg: [*:0]const u8,
                    sgb: [*:0]const u8,
                    dual: [*:0]const u8,
                    swz: [*:0]const u8,
                };
                const fast_arms = [_]FastArm{
                    .{ .label = "BM64_NSG16_SGB4_DUAL1_SWZ3", .bm = "64", .nsg = "16", .sgb = "4", .dual = "1", .swz = "3" },
                    .{ .label = "BM64_NSG16_SGB8_DUAL1_SWZ3", .bm = "64", .nsg = "16", .sgb = "8", .dual = "1", .swz = "3" },
                    .{ .label = "BM64_NSG8_SGB4_DUAL0_SWZ3", .bm = "64", .nsg = "8", .sgb = "4", .dual = "0", .swz = "3" },
                    .{ .label = "BM128_NSG16_SGB4_DUAL1_SWZ3", .bm = "128", .nsg = "16", .sgb = "4", .dual = "1", .swz = "3" },
                };
                const ds1_flops_40l: f64 = 40.0 * 2.0 * 8192.0 * 1024.0 * 2048.0 / 1.0e12;
                const ds1_iters: usize = 6;
                for (fast_arms) |arm| {
                    _ = setenv("TNX_DENSE_S1_FAST_BM", arm.bm, 1);
                    _ = setenv("TNX_DENSE_S1_FAST_NSG", arm.nsg, 1);
                    _ = setenv("TNX_DENSE_S1_FAST_SGB", arm.sgb, 1);
                    _ = setenv("TNX_DENSE_S1_FAST_DUAL", arm.dual, 1);
                    _ = setenv("TNX_DENSE_S1_FAST_SWZ", arm.swz, 1);
                    for (0..2) |_| {
                        var qw_d = try gemmI8BlockSwigluQuant(xq.q, sh_wgu, xq.s, sh_ws, st);
                        try evalSlice(&[_]mlx.mlx_array{ qw_d.q, qw_d.s });
                        qw_d.deinit();
                    }
                    var fd_tmp: [6]QuantI8 = undefined;
                    var fd_ev: [12]mlx.mlx_array = @splat(.{ .ctx = null });
                    const ts_df = nowNs();
                    for (0..ds1_iters) |i| {
                        fd_tmp[i] = try gemmI8BlockSwigluQuant(xq.q, sh_wgu, xq.s, sh_ws, st);
                        fd_ev[i * 2 + 0] = fd_tmp[i].q;
                        fd_ev[i * 2 + 1] = fd_tmp[i].s;
                    }
                    try evalSlice(&fd_ev);
                    const ms_df = @as(f64, @floatFromInt(nowNs() - ts_df)) / (@as(f64, @floatFromInt(ds1_iters)) * 1_000_000.0);
                    for (0..ds1_iters) |i| fd_tmp[i].deinit();
                    const ms_df_40l = ms_df * 40.0;
                    std.debug.print(
                        "  [TNX_MOE_BENCH] Dense S1 FAST ({s}) S=8192: 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
                        .{ arm.label, ms_df, ms_df_40l, ds1_flops_40l / (ms_df_40l / 1000.0) },
                    );
                }
            }
        }
    }

    // Also verify & benchmark prefill fused router (FUSED_MOE_MODE == 34) at S=8192, K=2048, E=256, topk=8
    {
        const rtr_envs = [_][*:0]const u8{
            "TNX_MOE_ROUTER_PF_BM",
            "TNX_MOE_ROUTER_PF_NSG",
            "TNX_MOE_ROUTER_PF_DYN",
        };
        var sv_r: [rtr_envs.len]SavedEnv = undefined;
        for (rtr_envs, 0..) |nm, idx| sv_r[idx] = try SavedEnv.save(nm);
        defer for (sv_r) |sv| sv.restore();

        const wr_buf = try alloc.alloc(f32, k_dim * n_exp);
        defer alloc.free(wr_buf);
        fillNormalBuf(wr_buf, 0x9933, true);
        const wsg_buf = try alloc.alloc(f32, k_dim);
        defer alloc.free(wsg_buf);
        fillNormalBuf(wsg_buf, 0x9944, true);

        const wr_f32 = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(n_exp) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wr_f32);
        var wr_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wr_bf);
        try mlx.check(mlx.mlx_astype(&wr_bf, wr_f32, .bfloat16, st));

        const wsg_f32 = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ @intCast(k_dim), 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(wsg_f32);
        var wsg_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsg_bf);
        try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f32, .bfloat16, st));

        try evalSlice(&[_]mlx.mlx_array{ x_bf16, wr_bf, wsg_bf });

        _ = setenv("TNX_MOE_ROUTER_PF_BM", "16", 1);
        _ = setenv("TNX_MOE_ROUTER_PF_NSG", "8", 1);
        _ = setenv("TNX_MOE_ROUTER_PF_DYN", "0", 1);

        var pf_fus = try moeRouterTopKGatePrefill(x_bf16, wr_bf, wsg_bf, @intCast(topk), .bfloat16, st);
        defer pf_fus.deinit();

        var rl_pf_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rl_pf_ref);
        try mlx.check(mlx.mlx_matmul(&rl_pf_ref, x_bf16, wr_bf, st));
        const rt_pf_ref = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
            st,
            rl_pf_ref,
            .{ .ctx = null },
            @intCast(topk),
            .softmax,
            true,
            1.0,
            .bfloat16,
            0,
            0,
            null,
        )) orelse return error.FusedRouterDeclined;
        defer _ = mlx.mlx_array_free(rt_pf_ref.inds);
        defer _ = mlx.mlx_array_free(rt_pf_ref.norm_scores);
        defer if (rt_pf_ref.gate_logit.ctx != null) {
            _ = mlx.mlx_array_free(rt_pf_ref.gate_logit);
        };
        var sg_pf_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sg_pf_ref);
        try mlx.check(mlx.mlx_matmul(&sg_pf_ref, x_bf16, wsg_bf, st));

        try evalSlice(&[_]mlx.mlx_array{ pf_fus.inds_u32, pf_fus.scores, pf_fus.sg_logit, rt_pf_ref.inds, rt_pf_ref.norm_scores, sg_pf_ref });

        var ig_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ig_i32);
        try mlx.check(mlx.mlx_astype(&ig_i32, pf_fus.inds_u32, .int32, st));
        var ir_i32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ir_i32);
        try mlx.check(mlx.mlx_astype(&ir_i32, rt_pf_ref.inds, .int32, st));
        try evalSlice(&[_]mlx.mlx_array{ ig_i32, ir_i32 });
        const ig_p = mlx.mlx_array_data_int32(ig_i32).?;
        const ir_p = mlx.mlx_array_data_int32(ir_i32).?;
        var rtr_inds_ok = true;
        for (0..m_rows * topk) |idx| {
            if (ig_p[idx] != ir_p[idx]) {
                std.debug.print("hint8_moe_fused S=8192 RouterPrefill idx={d} mismatch: got={d} ref={d}\n", .{ idx, ig_p[idx], ir_p[idx] });
                rtr_inds_ok = false;
                break;
            }
        }
        if (!rtr_inds_ok) ok = false;

        var rdot: f64 = 0.0;
        var rna: f64 = 0.0;
        var rnb: f64 = 0.0;
        for (0..m_rows * topk) |idx| {
            const gv = arrays.outAt(pf_fus.scores, .bfloat16, idx);
            const rv = arrays.outAt(rt_pf_ref.norm_scores, .bfloat16, idx);
            rdot += gv * rv;
            rna += gv * gv;
            rnb += rv * rv;
        }
        const cos_pf_sc = rdot / (@sqrt(rna * rnb) + 1e-30);
        var gdot: f64 = 0.0;
        var gna: f64 = 0.0;
        var gnb: f64 = 0.0;
        for (0..m_rows) |idx| {
            const gv = arrays.outAt(pf_fus.sg_logit, .bfloat16, idx);
            const rv = arrays.outAt(sg_pf_ref, .bfloat16, idx);
            gdot += gv * rv;
            gna += gv * gv;
            gnb += rv * rv;
        }
        const cos_pf_sg = gdot / (@sqrt(gna * gnb) + 1e-30);
        if (!(cos_pf_sc >= 0.99999 and cos_pf_sg >= 0.99999)) {
            std.debug.print("hint8_moe_fused S=8192 RouterPrefill cos_sc={d:.7} cos_sg={d:.7} -> FAIL\n", .{ cos_pf_sc, cos_pf_sg });
            ok = false;
        }

        if (std.c.getenv("TNX_MOE_BENCH") != null) {
            const RtrArm = struct { label: [*:0]const u8, bm: [*:0]const u8, nsg: [*:0]const u8, dyn: [*:0]const u8 };
            const rtr_arms = [_]RtrArm{
                .{ .label = "BM16_NSG8_BK64", .bm = "16", .nsg = "8", .dyn = "0" },
                .{ .label = "BM32_NSG8_BK64", .bm = "32", .nsg = "8", .dyn = "0" },
                .{ .label = "BM16_NSG8_DYN", .bm = "16", .nsg = "8", .dyn = "1" },
                .{ .label = "BM32_NSG8_DYN", .bm = "32", .nsg = "8", .dyn = "1" },
            };
            const rtr_flops_40l: f64 = 40.0 * 2.0 * 8192.0 * 257.0 * 2048.0 / 1.0e12;
            const rtr_iters: usize = 6;
            for (rtr_arms) |arm| {
                _ = setenv("TNX_MOE_ROUTER_PF_BM", arm.bm, 1);
                _ = setenv("TNX_MOE_ROUTER_PF_NSG", arm.nsg, 1);
                _ = setenv("TNX_MOE_ROUTER_PF_DYN", arm.dyn, 1);
                for (0..2) |_| {
                    var rw = try moeRouterTopKGatePrefill(x_bf16, wr_bf, wsg_bf, @intCast(topk), .bfloat16, st);
                    try evalSlice(&[_]mlx.mlx_array{ rw.inds_u32, rw.scores, rw.sg_logit });
                    rw.deinit();
                }
                var rt_tmp: [6]RouterTopKGateOut = undefined;
                var rt_ev: [18]mlx.mlx_array = @splat(.{ .ctx = null });
                const ts_rf = nowNs();
                for (0..rtr_iters) |i| {
                    rt_tmp[i] = try moeRouterTopKGatePrefill(x_bf16, wr_bf, wsg_bf, @intCast(topk), .bfloat16, st);
                    rt_ev[i * 3 + 0] = rt_tmp[i].inds_u32;
                    rt_ev[i * 3 + 1] = rt_tmp[i].scores;
                    rt_ev[i * 3 + 2] = rt_tmp[i].sg_logit;
                }
                try evalSlice(&rt_ev);
                const ms_rf = @as(f64, @floatFromInt(nowNs() - ts_rf)) / (@as(f64, @floatFromInt(rtr_iters)) * 1_000_000.0);
                for (0..rtr_iters) |i| rt_tmp[i].deinit();
                const ms_rf_40l = ms_rf * 40.0;
                std.debug.print(
                    "  [TNX_MOE_BENCH] RouterPrefill ({s}) S=8192 cos_sc={d:.6} cos_sg={d:.6}: 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
                    .{ arm.label, cos_pf_sc, cos_pf_sg, ms_rf, ms_rf_40l, rtr_flops_40l / (ms_rf_40l / 1000.0) },
                );
            }

            // Unfused baseline: mlx_matmul + moeRouterTopK(gate)
            for (0..2) |_| {
                var rlu = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rlu);
                try mlx.check(mlx.mlx_matmul(&rlu, x_bf16, wr_bf, st));
                const rtu = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
                    st,
                    rlu,
                    .{ .ctx = null },
                    @intCast(topk),
                    .softmax,
                    true,
                    1.0,
                    .bfloat16,
                    0,
                    0,
                    .{ .x = x_bf16, .w = wsg_bf },
                )) orelse return error.FusedRouterDeclined;
                try evalSlice(&[_]mlx.mlx_array{ rtu.inds, rtu.norm_scores, rtu.gate_logit });
                _ = mlx.mlx_array_free(rtu.inds);
                _ = mlx.mlx_array_free(rtu.norm_scores);
                _ = mlx.mlx_array_free(rtu.gate_logit);
            }
            var rtu_ev: [18]mlx.mlx_array = @splat(.{ .ctx = null });
            const ts_ru = nowNs();
            for (0..rtr_iters) |i| {
                var rlu = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rlu);
                try mlx.check(mlx.mlx_matmul(&rlu, x_bf16, wr_bf, st));
                const rtu = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
                    st,
                    rlu,
                    .{ .ctx = null },
                    @intCast(topk),
                    .softmax,
                    true,
                    1.0,
                    .bfloat16,
                    0,
                    0,
                    .{ .x = x_bf16, .w = wsg_bf },
                )) orelse return error.FusedRouterDeclined;
                rtu_ev[i * 3 + 0] = rtu.inds;
                rtu_ev[i * 3 + 1] = rtu.norm_scores;
                rtu_ev[i * 3 + 2] = rtu.gate_logit;
            }
            try evalSlice(&rtu_ev);
            const ms_ru = @as(f64, @floatFromInt(nowNs() - ts_ru)) / (@as(f64, @floatFromInt(rtr_iters)) * 1_000_000.0);
            for (rtu_ev) |arr_u| _ = mlx.mlx_array_free(arr_u);
            const ms_ru_40l = ms_ru * 40.0;
            std.debug.print(
                "  [TNX_MOE_BENCH] RouterPrefill unfused S=8192: 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
                .{ ms_ru, ms_ru_40l, rtr_flops_40l / (ms_ru_40l / 1000.0) },
            );

            // Benchmark HINT8 INT8 NAX fused router (FUSED_MOE_MODE == 35) across BM=16, 32, 64
            const fmt_r_bench: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };
            var wr_ek_tr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wr_ek_tr);
            try mlx.check(mlx.mlx_transpose(&wr_ek_tr, wr_bf, st));
            var wr_ek_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wr_ek_c);
            try mlx.check(mlx.mlx_contiguous(&wr_ek_c, wr_ek_tr, false, st));
            var wsg_1k_tr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wsg_1k_tr);
            try mlx.check(mlx.mlx_transpose(&wsg_1k_tr, wsg_bf, st));
            var wsg_1k_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wsg_1k_c);
            try mlx.check(mlx.mlx_contiguous(&wsg_1k_c, wsg_1k_tr, false, st));

            const root_b = @import("../root.zig");
            var qx_2k = try root_b.quantizeI8(x_bf16, fmt_r_bench, .x, st);
            defer qx_2k.deinit();
            var qwr_b = try root_b.quantizeI8(wr_ek_c, fmt_r_bench, .w, st);
            defer qwr_b.deinit();
            const wsg_rot_2d_b = try root_b.rotateHint8(wsg_1k_c, 256, .float32, st);
            defer _ = mlx.mlx_array_free(wsg_rot_2d_b);
            var wsg_rot_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wsg_rot_b);
            try mlx.check(mlx.mlx_reshape(&wsg_rot_b, wsg_rot_2d_b, &[_]c_int{@intCast(k_dim)}, 1, st));
            try evalSlice(&[_]mlx.mlx_array{ qx_2k.q, qx_2k.s, qwr_b.q, qwr_b.s, wsg_rot_b });

            const sv_i8_bm = try SavedEnv.save("TNX_MOE_ROUTER_I8_BM");
            defer sv_i8_bm.restore();
            const sv_i8_nsg = try SavedEnv.save("TNX_MOE_ROUTER_I8_NSG");
            defer sv_i8_nsg.restore();
            _ = setenv("TNX_MOE_ROUTER_I8_NSG", "8", 1);

            for ([_][*:0]const u8{ "16", "32", "64" }) |bm_i8| {
                _ = setenv("TNX_MOE_ROUTER_I8_BM", bm_i8, 1);
                for (0..2) |_| {
                    var rw_i8 = try moeRouterTopKGatePrefillI8(qx_2k.q, qx_2k.s, qwr_b.q, qwr_b.s, wsg_rot_b, @intCast(topk), .bfloat16, st);
                    try evalSlice(&[_]mlx.mlx_array{ rw_i8.inds_u32, rw_i8.scores, rw_i8.sg_logit });
                    rw_i8.deinit();
                }
                var ri8_tmp: [6]RouterTopKGateOut = undefined;
                var ri8_ev: [18]mlx.mlx_array = @splat(.{ .ctx = null });
                const ts_i8 = nowNs();
                for (0..rtr_iters) |i| {
                    ri8_tmp[i] = try moeRouterTopKGatePrefillI8(qx_2k.q, qx_2k.s, qwr_b.q, qwr_b.s, wsg_rot_b, @intCast(topk), .bfloat16, st);
                    ri8_ev[i * 3 + 0] = ri8_tmp[i].inds_u32;
                    ri8_ev[i * 3 + 1] = ri8_tmp[i].scores;
                    ri8_ev[i * 3 + 2] = ri8_tmp[i].sg_logit;
                }
                try evalSlice(&ri8_ev);
                const ms_i8 = @as(f64, @floatFromInt(nowNs() - ts_i8)) / (@as(f64, @floatFromInt(rtr_iters)) * 1_000_000.0);
                for (0..rtr_iters) |i| ri8_tmp[i].deinit();
                const ms_i8_40l = ms_i8 * 40.0;
                std.debug.print(
                    "  [TNX_MOE_BENCH] RouterPrefillI8 (BM={s},NSG=8) S=8192: 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
                    .{ bm_i8, ms_i8, ms_i8_40l, rtr_flops_40l / (ms_i8_40l / 1000.0) },
                );
            }
        }
    }
    return ok;
}

fn checkOddTailDecode(m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, seed: u64, st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const total_pairs = m_rows * topk;
    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, seed);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 5, false);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, seed + 9);

    const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, st);
    defer _ = mlx.mlx_array_free(x_rot);
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    const act_rot = try moeGemvStage1SwigluRot(x_rot, weights.w_gu, weights.ws_gu, inds_arr, @intCast(m_rows), @intCast(k_dim), @intCast(inter), @intCast(topk), st);
    defer _ = mlx.mlx_array_free(act_rot);
    const y_fused = try moeGemvStage2WeightedSum(act_rot, weights.w_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_rows), @intCast(k_dim), @intCast(inter), @intCast(topk), .float32, st);
    defer _ = mlx.mlx_array_free(y_fused);
    try mlx.check(mlx.mlx_array_eval(y_fused));

    // Reference via rotated host/f32 MLX dequantized matmul
    try mlx.check(mlx.mlx_array_eval(x_rot));
    const xr_ptr = (mlx.mlx_array_data_float32(x_rot) orelse return error.NoHostData)[0 .. m_rows * k_dim];
    try mlx.check(mlx.mlx_array_eval(weights.ws_gu));
    try mlx.check(mlx.mlx_array_eval(weights.ws_dn));
    const wgu_q = try readInt8AsI32(weights.w_gu, n_exp * 2 * inter * k_dim, st);
    defer alloc.free(wgu_q);
    const wgu_s = mlx.mlx_array_data_float32(weights.ws_gu) orelse return error.NoHostData;
    const wdn_q = try readInt8AsI32(weights.w_dn, n_exp * k_dim * inter, st);
    defer alloc.free(wdn_q);
    const wdn_s = mlx.mlx_array_data_float32(weights.ws_dn) orelse return error.NoHostData;

    const nb_k = @divExact(k_dim, 256);
    const nb_i = @divExact(inter, 256);
    const ref_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(ref_v);
    @memset(ref_v, 0.0);
    const sw_row = try alloc.alloc(f32, inter);
    defer alloc.free(sw_row);

    for (0..m_rows) |tok| {
        const xr = xr_ptr[tok * k_dim ..][0..k_dim];
        for (0..topk) |ti| {
            const pair = tok * topk + ti;
            const ex = @as(usize, inds_buf[pair]);
            const sc = scores_buf[pair];
            for (0..inter) |ci| {
                var acc_g: f32 = 0.0;
                var acc_u: f32 = 0.0;
                for (0..nb_k) |gb| {
                    var dg: f32 = 0.0;
                    var du: f32 = 0.0;
                    const g_off = (ex * 2 * inter + ci) * k_dim + gb * 256;
                    const u_off = (ex * 2 * inter + inter + ci) * k_dim + gb * 256;
                    for (0..256) |kk| {
                        const xv = xr[gb * 256 + kk];
                        dg += @as(f32, @floatFromInt(wgu_q[g_off + kk])) * xv;
                        du += @as(f32, @floatFromInt(wgu_q[u_off + kk])) * xv;
                    }
                    acc_g = @mulAdd(f32, dg, wgu_s[(ex * 2 * inter + ci) * nb_k + gb], acc_g);
                    acc_u = @mulAdd(f32, du, wgu_s[(ex * 2 * inter + inter + ci) * nb_k + gb], acc_u);
                }
                sw_row[ci] = (acc_g / (1.0 + @exp(-acc_g))) * acc_u;
            }
            bf64.rotateRow(sw_row, 256);
            for (0..k_dim) |ko| {
                var acc_d: f32 = 0.0;
                for (0..nb_i) |gb| {
                    var dd: f32 = 0.0;
                    const d_off = (ex * k_dim + ko) * inter + gb * 256;
                    for (0..256) |kk| {
                        dd += @as(f32, @floatFromInt(wdn_q[d_off + kk])) * sw_row[gb * 256 + kk];
                    }
                    acc_d = @mulAdd(f32, dd, wdn_s[(ex * k_dim + ko) * nb_i + gb], acc_d);
                }
                ref_v[tok * k_dim + ko] += @as(f64, acc_d * sc);
            }
        }
    }

    const got_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(got_v);
    for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_fused, .float32, idx);
    const diff_l2 = relL2Slice(got_v, ref_v);
    const pass = diff_l2 <= 1e-4;
    if (!pass) std.debug.print("hint8_moe_fused odd-tail decode K={d} inter={d}: rel_l2={e:.3} -> FAIL\n", .{ k_dim, inter, diff_l2 });
    return pass;
}

fn checkRouteTilesParity(m_rows: usize, n_exp: usize, topk: usize, skewed: bool, seed: u64, st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const total_pairs = m_rows * topk;
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, seed);
    if (skewed) {
        // Skew tail experts heavily to verify descending expert sort across both MODE 7 and MODE 9.
        for (inds_buf, 0..) |*ex_p, idx| {
            if ((idx & 3) == 0) {
                ex_p.* = @intCast(n_exp - 1 - (idx % 4));
            } else if ((idx % 7) == 0) {
                ex_p.* = @intCast((n_exp / 2) + (idx % 8));
            }
        }
    }

    var bt = try buildSortedTiles(inds_buf, m_rows, topk, n_exp);
    defer bt.deinit();
    try mlx.check(mlx.mlx_array_eval(bt.tcount));
    try mlx.check(mlx.mlx_array_eval(bt.tiles));

    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    var rt = try moeRouteTilesB256(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), st);
    defer rt.deinit();
    try mlx.check(mlx.mlx_array_eval(rt.count));
    try mlx.check(mlx.mlx_array_eval(rt.tiles));
    try mlx.check(mlx.mlx_array_eval(rt.rmap));
    try mlx.check(mlx.mlx_array_eval(rt.order));

    const ref_tcount = (mlx.mlx_array_data_uint32(bt.tcount) orelse return error.NoHostData)[0];
    const got_tcount = (mlx.mlx_array_data_uint32(rt.count) orelse return error.NoHostData)[0];
    if (got_tcount != ref_tcount) {
        std.debug.print("routeTiles pairs={d}: tcount got={d} ref={d} -> FAIL\n", .{ total_pairs, got_tcount, ref_tcount });
        return false;
    }
    const ref_tiles = mlx.mlx_array_data_uint32(bt.tiles) orelse return error.NoHostData;
    const got_tiles = mlx.mlx_array_data_uint32(rt.tiles) orelse return error.NoHostData;
    for (0..@as(usize, ref_tcount) * 4) |idx| {
        if (got_tiles[idx] != ref_tiles[idx]) {
            std.debug.print("routeTiles pairs={d}: tiles[{d}] got={d} ref={d} -> FAIL\n", .{ total_pairs, idx, got_tiles[idx], ref_tiles[idx] });
            return false;
        }
    }

    const got_rmap = mlx.mlx_array_data_uint32(rt.rmap) orelse return error.NoHostData;
    const got_order = mlx.mlx_array_data_uint32(rt.order) orelse return error.NoHostData;
    const seen = try alloc.alloc(u8, total_pairs);
    defer alloc.free(seen);
    @memset(seen, 0);

    for (0..ref_tcount) |ti| {
        const row0 = got_tiles[ti * 4 + 0];
        const ex = got_tiles[ti * 4 + 1];
        const rows_t = got_tiles[ti * 4 + 2];
        for (0..rows_t) |r| {
            const pos = row0 + r;
            const pair = got_order[pos];
            const tok = got_rmap[pos];
            if (pair >= total_pairs or seen[pair] != 0 or tok != pair / topk or inds_buf[pair] != ex) {
                std.debug.print("routeTiles pairs={d}: invalid entry pos={d} pair={d} tok={d} ex={d} -> FAIL\n", .{ total_pairs, pos, pair, tok, ex });
                return false;
            }
            seen[pair] = 1;
        }
    }
    for (seen, 0..) |s_flag, p| {
        if (s_flag == 0) {
            std.debug.print("routeTiles pairs={d}: missing pair={d} -> FAIL\n", .{ total_pairs, p });
            return false;
        }
    }
    return true;
}

fn checkGroupedDecodeParity(m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, high_overlap: bool, out_dt: mlx.mlx_dtype, seed: u64, st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const total_pairs = m_rows * topk;
    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, seed);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 17, false);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    if (high_overlap) {
        // Tree-like overlapping routing onto ~min(12, n_exp) experts
        const pool_n: usize = @min(n_exp, @as(usize, 12));
        for (0..m_rows) |r| {
            for (0..topk) |t| {
                inds_buf[r * topk + t] = @intCast((t * 3 + (r & 1)) % pool_n);
                scores_buf[r * topk + t] = 1.0 / @as(f32, @floatFromInt(topk));
            }
        }
    } else {
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, seed + 23);
    }

    const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, st);
    defer _ = mlx.mlx_array_free(x_rot);
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    var grp = try moeGroupSmallM(inds_arr, @intCast(total_pairs), @intCast(n_exp), st);
    defer grp.deinit();
    const y1_g = try moeGroupedGemvB256(x_rot, weights.w_gu, weights.ws_gu, &grp, null, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, out_dt, st);
    defer _ = mlx.mlx_array_free(y1_g);
    const act_g = try swigluRotHint8(y1_g, .float32, st);
    defer _ = mlx.mlx_array_free(act_g);
    const y2_p = try moeGroupedGemvB256(act_g, weights.w_dn, weights.ws_dn, &grp, scores_arr, @intCast(total_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, out_dt, st);
    defer _ = mlx.mlx_array_free(y2_p);
    const y_got = try moeSumTopK(y2_p, @intCast(m_rows), @intCast(k_dim), @intCast(topk), out_dt, st);
    defer _ = mlx.mlx_array_free(y_got);

    const y_ref = if (@rem(k_dim, 512) == 0) blk_r512: {
        const y1_r = try hint8_moe.moeGemvB256(x_rot, weights.w_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, out_dt, st);
        defer _ = mlx.mlx_array_free(y1_r);
        const act_r = try swigluRotHint8(y1_r, .float32, st);
        defer _ = mlx.mlx_array_free(act_r);
        break :blk_r512 try moeGemvStage2WeightedSum(act_r, weights.w_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_rows), @intCast(k_dim), @intCast(inter), @intCast(topk), out_dt, st);
    } else blk_r256: {
        const act_r = try moeGemvStage1SwigluRot(x_rot, weights.w_gu, weights.ws_gu, inds_arr, @intCast(m_rows), @intCast(k_dim), @intCast(inter), @intCast(topk), st);
        defer _ = mlx.mlx_array_free(act_r);
        break :blk_r256 try moeGemvStage2WeightedSum(act_r, weights.w_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_rows), @intCast(k_dim), @intCast(inter), @intCast(topk), out_dt, st);
    };
    defer _ = mlx.mlx_array_free(y_ref);

    try mlx.check(mlx.mlx_array_eval(y_got));
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const got_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(got_v);
    const ref_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(ref_v);
    for (0..m_rows * k_dim) |idx| {
        got_v[idx] = arrays.outAt(y_got, out_dt, idx);
        ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }
    const diff_l2 = relL2Slice(got_v, ref_v);
    const tol: f64 = if (out_dt == .float32) 1e-4 else 5e-3;
    const pass = diff_l2 <= tol;
    if (!pass) std.debug.print("grouped decode M={d} K={d} overlap={any}: rel_l2={e:.3} -> FAIL\n", .{ m_rows, k_dim, high_overlap, diff_l2 });
    return pass;
}

fn checkAddSharedGateParity(m_rows: usize, k_dim: usize, rt_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, seed: u64, st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const r_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(r_buf);
    const s_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(s_buf);
    const g_buf = try alloc.alloc(f32, m_rows);
    defer alloc.free(g_buf);
    fillNormalBuf(r_buf, seed + 1, false);
    fillNormalBuf(s_buf, seed + 2, false);
    fillNormalBuf(g_buf, seed + 3, false);

    const r_f32 = mlx.mlx_array_new_data(r_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(r_f32);
    var r_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r_arr);
    try mlx.check(mlx.mlx_astype(&r_arr, r_f32, rt_dt, st));

    const s_f32 = mlx.mlx_array_new_data(s_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(s_f32);
    var s_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_arr);
    try mlx.check(mlx.mlx_astype(&s_arr, s_f32, .bfloat16, st));

    const g_f32 = mlx.mlx_array_new_data(g_buf.ptr, &[_]c_int{ @intCast(m_rows), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(g_f32);
    var g_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_arr);
    try mlx.check(mlx.mlx_astype(&g_arr, g_f32, .bfloat16, st));

    const y_got = try moeAddSharedGate(r_arr, s_arr, g_arr, @intCast(m_rows), @intCast(k_dim), out_dt, st);
    defer _ = mlx.mlx_array_free(y_got);

    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g_arr, st));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, s_arr, sig, st));
    var r_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r_cast);
    try mlx.check(mlx.mlx_astype(&r_cast, r_arr, .bfloat16, st));
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, r_cast, prod, st));
    var y_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref);
    try mlx.check(mlx.mlx_astype(&y_ref, sum, out_dt, st));

    try mlx.check(mlx.mlx_array_eval(y_got));
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const got_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(got_v);
    const ref_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(ref_v);
    for (0..m_rows * k_dim) |idx| {
        got_v[idx] = arrays.outAt(y_got, out_dt, idx);
        ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
    }
    const diff_l2 = relL2Slice(got_v, ref_v);
    const pass = diff_l2 <= 5e-3;
    if (!pass) std.debug.print("addSharedGate M={d} K={d} rt={d}: rel_l2={e:.3} -> FAIL\n", .{ m_rows, k_dim, @backingInt(rt_dt), diff_l2 });
    return pass;
}

fn checkDecodeSharedParity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const inter: usize = 512;
    const k_dim: usize = 2048;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xFA00);
    defer weights.deinit();

    var prng = std.Random.DefaultPrng.init(0xFA10);
    const rng = prng.random();
    const w_sgu_buf = try alloc.alloc(i8, 2 * inter * k_dim);
    defer alloc.free(w_sgu_buf);
    for (w_sgu_buf) |*qp| qp.* = rng.intRangeAtMost(i8, -127, 127);
    const ws_sgu_buf = try alloc.alloc(f32, (k_dim / 256) * (2 * inter));
    defer alloc.free(ws_sgu_buf);
    for (ws_sgu_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_sdn_buf = try alloc.alloc(i8, k_dim * inter);
    defer alloc.free(w_sdn_buf);
    for (w_sdn_buf) |*qp| qp.* = rng.intRangeAtMost(i8, -127, 127);
    const ws_sdn_buf = try alloc.alloc(f32, (inter / 256) * k_dim);
    defer alloc.free(ws_sdn_buf);
    for (ws_sdn_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const w_sgu_arr = mlx.mlx_array_new_data(w_sgu_buf.ptr, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sgu_arr);
    const ws_sgu_arr = mlx.mlx_array_new_data(ws_sgu_buf.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(2 * inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sgu_arr);
    const w_sdn_arr = mlx.mlx_array_new_data(w_sdn_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sdn_arr);
    const ws_sdn_arr = mlx.mlx_array_new_data(ws_sdn_buf.ptr, &[_]c_int{ @intCast(inter / 256), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sdn_arr);

    var ok = true;
    for ([_]usize{ 1, 3, 5, 8 }) |m_rows| {
        const total_pairs = m_rows * topk;
        const x_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, 0xFA20 + m_rows, false);

        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xFA30 + m_rows);

        const gate_buf = try alloc.alloc(f32, m_rows);
        defer alloc.free(gate_buf);
        fillNormalBuf(gate_buf, 0xFA40 + m_rows, false);

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_rows), 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(gate_f32);

        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            const x_rot = try hint8_gemv.rotateHint8(x_f32, 256, out_dt, st);
            defer _ = mlx.mlx_array_free(x_rot);
            var scores_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scores_dt);
            try mlx.check(mlx.mlx_astype(&scores_dt, scores_f32, out_dt, st));
            var gate_dt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gate_dt);
            try mlx.check(mlx.mlx_astype(&gate_dt, gate_f32, out_dt, st));

            // Fused 2-kernel routed+shared path
            const act_rot_all = try moeGemvStage1SwigluRotWithShared(
                x_rot,
                weights.w_gu,
                weights.ws_gu,
                inds_arr,
                w_sgu_arr,
                ws_sgu_arr,
                @intCast(m_rows),
                @intCast(k_dim),
                @intCast(inter),
                @intCast(topk),
                out_dt,
                st,
            );
            defer _ = mlx.mlx_array_free(act_rot_all);
            const y_fused = try moeGemvStage2WeightedSumInlineShared(
                act_rot_all,
                weights.w_dn,
                weights.ws_dn,
                inds_arr,
                scores_dt,
                w_sdn_arr,
                ws_sdn_arr,
                gate_dt,
                @intCast(m_rows),
                @intCast(k_dim),
                @intCast(inter),
                @intCast(topk),
                out_dt,
                st,
            );
            defer _ = mlx.mlx_array_free(y_fused);

            // Separate routed + shared reference path
            const act_routed = try moeGemvStage1SwigluRotWithDtype(
                x_rot,
                weights.w_gu,
                weights.ws_gu,
                inds_arr,
                @intCast(m_rows),
                @intCast(k_dim),
                @intCast(inter),
                @intCast(topk),
                out_dt,
                st,
            );
            defer _ = mlx.mlx_array_free(act_routed);
            const y_routed = try moeGemvStage2WeightedSum(
                act_routed,
                weights.w_dn,
                weights.ws_dn,
                inds_arr,
                scores_dt,
                @intCast(m_rows),
                @intCast(k_dim),
                @intCast(inter),
                @intCast(topk),
                out_dt,
                st,
            );
            defer _ = mlx.mlx_array_free(y_routed);

            const s_gu = try hint8_gemv.gemvHint8PreRotated(x_rot, w_sgu_arr, ws_sgu_arr, out_dt, st);
            defer _ = mlx.mlx_array_free(s_gu);
            const s_act_rot = try swigluRotHint8(s_gu, out_dt, st);
            defer _ = mlx.mlx_array_free(s_act_rot);
            const s_down = try hint8_gemv.gemvHint8PreRotated(s_act_rot, w_sdn_arr, ws_sdn_arr, out_dt, st);
            defer _ = mlx.mlx_array_free(s_down);
            const y_ref = try moeAddSharedGate(y_routed, s_down, gate_dt, @intCast(m_rows), @intCast(k_dim), out_dt, st);
            defer _ = mlx.mlx_array_free(y_ref);

            try mlx.check(mlx.mlx_array_eval(y_fused));
            try mlx.check(mlx.mlx_array_eval(y_ref));

            const n_out = m_rows * k_dim;
            const got_v = try alloc.alloc(f64, n_out);
            defer alloc.free(got_v);
            const ref_v = try alloc.alloc(f64, n_out);
            defer alloc.free(ref_v);
            for (0..n_out) |idx| {
                got_v[idx] = arrays.outAt(y_fused, out_dt, idx);
                ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
            }
            const diff_l2 = relL2Slice(got_v, ref_v);
            const lim: f64 = if (out_dt == .float32) 2e-4 else 5e-3;
            if (diff_l2 > lim) {
                std.debug.print("hint8_moe_fused decode+shared M={d} out={d}: rel_l2={e:.3} -> FAIL\n", .{ m_rows, @backingInt(out_dt), diff_l2 });
                ok = false;
            }

            // High-occupancy 3-kernel Stage-1 + swigluRot + Stage-2 routed+shared parity (NSG=4/8, ROWS_SG=1/2)
            for ([_][2]c_int{ .{ 4, 2 }, .{ 8, 2 }, .{ 8, 1 } }) |cfg| {
                const y1_v24 = try moeGemvStage1WithSharedOpts(
                    x_rot,
                    weights.w_gu,
                    weights.ws_gu,
                    inds_arr,
                    w_sgu_arr,
                    ws_sgu_arr,
                    @intCast(m_rows),
                    @intCast(k_dim),
                    @intCast(inter),
                    @intCast(topk),
                    cfg[0],
                    cfg[1],
                    out_dt,
                    st,
                );
                defer _ = mlx.mlx_array_free(y1_v24);
                const act_v24 = try swigluRotHint8(y1_v24, out_dt, st);
                defer _ = mlx.mlx_array_free(act_v24);
                const y_v24 = try moeGemvStage2WeightedSumInlineShared(
                    act_v24,
                    weights.w_dn,
                    weights.ws_dn,
                    inds_arr,
                    scores_dt,
                    w_sdn_arr,
                    ws_sdn_arr,
                    gate_dt,
                    @intCast(m_rows),
                    @intCast(k_dim),
                    @intCast(inter),
                    @intCast(topk),
                    out_dt,
                    st,
                );
                defer _ = mlx.mlx_array_free(y_v24);
                try mlx.check(mlx.mlx_array_eval(y_v24));
                for (0..n_out) |idx| got_v[idx] = arrays.outAt(y_v24, out_dt, idx);
                const diff_v24 = relL2Slice(got_v, ref_v);
                if (diff_v24 > lim) {
                    std.debug.print("hint8_moe_fused decode+shared v24 (nsg={d},rsg={d}) M={d} out={d}: rel_l2={e:.3} -> FAIL\n", .{ cfg[0], cfg[1], m_rows, @backingInt(out_dt), diff_v24 });
                    ok = false;
                }
            }
        }
    }
    return ok;
}

fn checkDenseStage1Parity(m_rows: usize, k_dim: usize, inter: usize, seed: u64, st: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;
    const fmt_k = bf64.Format.hint8(k_dim).?;
    const fmt_i = bf64.Format.hint8(inter).?;

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 1, false);
    const wgu_buf = try alloc.alloc(f32, 2 * inter * k_dim);
    defer alloc.free(wgu_buf);
    fillNormalBuf(wgu_buf, seed + 2, false);
    const wdn_buf = try alloc.alloc(f32, k_dim * inter);
    defer alloc.free(wdn_buf);
    fillNormalBuf(wdn_buf, seed + 3, false);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    const wgu_f32 = mlx.mlx_array_new_data(wgu_buf.ptr, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wgu_f32);
    const wdn_f32 = mlx.mlx_array_new_data(wdn_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wdn_f32);

    var qx = try root.quantizeI8(x_f32, fmt_k, .x, st);
    defer qx.deinit();
    var qw_gu = try root.quantizeI8(wgu_f32, fmt_k, .w, st);
    defer qw_gu.deinit();
    var qw_dn = try root.quantizeI8(wdn_f32, fmt_i, .w, st);
    defer qw_dn.deinit();

    var q_fus = try gemmI8BlockSwigluQuant(qx.q, qw_gu.q, qx.s, qw_gu.s, st);
    defer q_fus.deinit();

    const cfg_gu = root.blockConfigFor(fmt_k, @intCast(m_rows), @intCast(2 * inter), @intCast(k_dim)).?;
    const s_gu_ref = try root.gemmI8Block(qx.q, qw_gu.q, qx.s, qw_gu.s, cfg_gu, .bfloat16, st);
    defer _ = mlx.mlx_array_free(s_gu_ref);
    var q_ref = try swigluQuantHint8(s_gu_ref, fmt_i, st);
    defer q_ref.deinit();

    var y_fus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_fus);
    var y_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_ref);
    if (fmt_i.scale == .row) {
        var qs_f_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qs_f_1d);
        try mlx.check(mlx.mlx_reshape(&qs_f_1d, q_fus.s, &[_]c_int{@intCast(m_rows)}, 1, st));
        y_fus = try root.gemmI8(q_fus.q, qs_f_1d, qw_dn.q, qw_dn.s, .bfloat16, st);
        y_ref = try root.gemmI8(q_ref.q, q_ref.s, qw_dn.q, qw_dn.s, .bfloat16, st);
    } else {
        const cfg_dn = root.blockConfigFor(fmt_i, @intCast(m_rows), @intCast(k_dim), @intCast(inter)).?;
        y_fus = try root.gemmI8Block(q_fus.q, qw_dn.q, q_fus.s, qw_dn.s, cfg_dn, .bfloat16, st);
        y_ref = try root.gemmI8Block(q_ref.q, qw_dn.q, q_ref.s, qw_dn.s, cfg_dn, .bfloat16, st);
    }

    try mlx.check(mlx.mlx_array_eval(q_fus.q));
    try mlx.check(mlx.mlx_array_eval(q_fus.s));
    try mlx.check(mlx.mlx_array_eval(y_fus));
    try mlx.check(mlx.mlx_array_eval(y_ref));

    const n_out = m_rows * k_dim;
    const got_v = try alloc.alloc(f64, n_out);
    defer alloc.free(got_v);
    const ref_v = try alloc.alloc(f64, n_out);
    defer alloc.free(ref_v);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..n_out) |idx| {
        const g = arrays.outAt(y_fus, .bfloat16, idx);
        const r = arrays.outAt(y_ref, .bfloat16, idx);
        got_v[idx] = g;
        ref_v[idx] = r;
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const diff_l2 = relL2Slice(got_v, ref_v);
    const cos = dot / (@sqrt(na * nb) + 1e-30);
    const pass = std.math.isFinite(diff_l2) and std.math.isFinite(cos) and cos >= 0.9999 and diff_l2 < 1e-2;
    if (!pass) {
        std.debug.print("denseStage1 M={d} K={d} inter={d}: cos={d:.6} rel_l2={e:.3} -> FAIL\n", .{ m_rows, k_dim, inter, cos, diff_l2 });
    }
    return pass;
}

fn checkDenseStage1FastParity(st: mlx.mlx_stream) !bool {
    const env_names = [_][*:0]const u8{
        "TNX_DENSE_S1_FAST",
        "TNX_DENSE_S1_FAST_BM",
        "TNX_DENSE_S1_FAST_NSG",
        "TNX_DENSE_S1_FAST_SGB",
        "TNX_DENSE_S1_FAST_DUAL",
        "TNX_DENSE_S1_FAST_SWZ",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    const FastCfg = struct {
        bm: [*:0]const u8,
        nsg: [*:0]const u8,
        sgb: [*:0]const u8,
        dual: [*:0]const u8,
        swz: [*:0]const u8,
    };
    const fast_cfgs = [_]FastCfg{
        .{ .bm = "64", .nsg = "16", .sgb = "4", .dual = "1", .swz = "3" },
        .{ .bm = "64", .nsg = "16", .sgb = "8", .dual = "1", .swz = "3" },
        .{ .bm = "64", .nsg = "8", .sgb = "4", .dual = "0", .swz = "3" },
        .{ .bm = "128", .nsg = "16", .sgb = "4", .dual = "1", .swz = "3" },
        .{ .bm = "64", .nsg = "16", .sgb = "2", .dual = "1", .swz = "0" },
    };
    _ = setenv("TNX_DENSE_S1_FAST", "1", 1);
    var ok = true;
    for (fast_cfgs, 0..) |cfg, ci| {
        _ = setenv("TNX_DENSE_S1_FAST_BM", cfg.bm, 1);
        _ = setenv("TNX_DENSE_S1_FAST_NSG", cfg.nsg, 1);
        _ = setenv("TNX_DENSE_S1_FAST_SGB", cfg.sgb, 1);
        _ = setenv("TNX_DENSE_S1_FAST_DUAL", cfg.dual, 1);
        _ = setenv("TNX_DENSE_S1_FAST_SWZ", cfg.swz, 1);
        for ([_]usize{ 17, 64, 77, 256 }) |m_rows| {
            const p = try checkDenseStage1Parity(m_rows, 2048, 512, 0xFA00 + m_rows + ci * 1000, st);
            if (!p) {
                std.debug.print("denseStage1Fast (BM={s},NSG={s},SGB={s},DUAL={s},SWZ={s}) M={d} -> FAIL\n", .{ cfg.bm, cfg.nsg, cfg.sgb, cfg.dual, cfg.swz, m_rows });
                ok = false;
            }
        }
    }
    return ok;
}

fn checkRouterTopKGatePrefillParity(
    m_rows: usize,
    k_dim: usize,
    e_cnt: usize,
    topk: usize,
    out_dt: mlx.mlx_dtype,
    bm_str: [*:0]const u8,
    nsg_str: [*:0]const u8,
    dyn_str: [*:0]const u8,
    seed: u64,
    st: mlx.mlx_stream,
) !bool {
    const env_names = [_][*:0]const u8{
        "TNX_MOE_ROUTER_PF_BM",
        "TNX_MOE_ROUTER_PF_NSG",
        "TNX_MOE_ROUTER_PF_DYN",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_ROUTER_PF_BM", bm_str, 1);
    _ = setenv("TNX_MOE_ROUTER_PF_NSG", nsg_str, 1);
    _ = setenv("TNX_MOE_ROUTER_PF_DYN", dyn_str, 1);

    const alloc = std.heap.c_allocator;
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 1, true);
    const wr_buf = try alloc.alloc(f32, k_dim * e_cnt);
    defer alloc.free(wr_buf);
    fillNormalBuf(wr_buf, seed + 2, true);
    const wsg_buf = try alloc.alloc(f32, k_dim);
    defer alloc.free(wsg_buf);
    fillNormalBuf(wsg_buf, seed + 3, true);

    const x_f = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f);
    const wr_f = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(e_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wr_f);
    const wsg_f = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ @intCast(k_dim), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsg_f);

    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f, .bfloat16, st));
    var wr_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_bf);
    try mlx.check(mlx.mlx_astype(&wr_bf, wr_f, .bfloat16, st));
    var wsg_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_bf);
    try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f, .bfloat16, st));
    try evalSlice(&[_]mlx.mlx_array{ x_bf, wr_bf, wsg_bf });

    var fus = try moeRouterTopKGatePrefill(x_bf, wr_bf, wsg_bf, @intCast(topk), out_dt, st);
    defer fus.deinit();

    var rl_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rl_ref);
    try mlx.check(mlx.mlx_matmul(&rl_ref, x_bf, wr_bf, st));
    const rt_ref = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
        st,
        rl_ref,
        .{ .ctx = null },
        @intCast(topk),
        .softmax,
        true,
        1.0,
        out_dt,
        0,
        0,
        null,
    )) orelse return error.FusedRouterDeclined;
    defer _ = mlx.mlx_array_free(rt_ref.inds);
    defer _ = mlx.mlx_array_free(rt_ref.norm_scores);
    defer if (rt_ref.gate_logit.ctx != null) {
        _ = mlx.mlx_array_free(rt_ref.gate_logit);
    };
    var sg_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_ref);
    try mlx.check(mlx.mlx_matmul(&sg_ref, x_bf, wsg_bf, st));

    try evalSlice(&[_]mlx.mlx_array{ fus.inds_u32, fus.scores, fus.sg_logit, rt_ref.inds, rt_ref.norm_scores, sg_ref });

    var inds_g_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_g_i32);
    try mlx.check(mlx.mlx_astype(&inds_g_i32, fus.inds_u32, .int32, st));
    var inds_r_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_r_i32);
    try mlx.check(mlx.mlx_astype(&inds_r_i32, rt_ref.inds, .int32, st));
    try evalSlice(&[_]mlx.mlx_array{ inds_g_i32, inds_r_i32 });
    const ig_ptr = mlx.mlx_array_data_int32(inds_g_i32).?;
    const ir_ptr = mlx.mlx_array_data_int32(inds_r_i32).?;
    for (0..m_rows * topk) |idx| {
        if (ig_ptr[idx] != ir_ptr[idx]) {
            std.debug.print("moeRouterTopKGatePrefill M={d} E={d} K={d} (BM={s},NSG={s},DYN={s}) idx={d} mismatch: got={d} ref={d}\n", .{ m_rows, e_cnt, k_dim, bm_str, nsg_str, dyn_str, idx, ig_ptr[idx], ir_ptr[idx] });
            return false;
        }
    }

    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..m_rows * topk) |idx| {
        const g = arrays.outAt(fus.scores, out_dt, idx);
        const r = arrays.outAt(rt_ref.norm_scores, out_dt, idx);
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const cos_sc = dot / (@sqrt(na * nb) + 1e-30);

    var sdot: f64 = 0.0;
    var sna: f64 = 0.0;
    var snb: f64 = 0.0;
    for (0..m_rows) |idx| {
        const g = arrays.outAt(fus.sg_logit, out_dt, idx);
        const r = arrays.outAt(sg_ref, .bfloat16, idx);
        sdot += g * r;
        sna += g * g;
        snb += r * r;
    }
    const cos_sg = sdot / (@sqrt(sna * snb) + 1e-30);
    if (!(cos_sc >= 0.99999 and cos_sg >= 0.99999)) {
        std.debug.print("moeRouterTopKGatePrefill M={d} E={d} K={d} (BM={s},NSG={s},DYN={s}): cos_sc={d:.7} cos_sg={d:.7} -> FAIL\n", .{ m_rows, e_cnt, k_dim, bm_str, nsg_str, dyn_str, cos_sc, cos_sg });
        return false;
    }
    return true;
}

fn checkRouterTopKGateParity(
    m_rows: usize,
    k_dim: usize,
    e_cnt: usize,
    topk: usize,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    st: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 1, true);
    const wr_buf = try alloc.alloc(f32, k_dim * e_cnt);
    defer alloc.free(wr_buf);
    fillNormalBuf(wr_buf, seed + 2, true);
    const wsg_buf = try alloc.alloc(f32, k_dim);
    defer alloc.free(wsg_buf);
    fillNormalBuf(wsg_buf, seed + 3, true);

    const x_f = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f);
    const wr_f = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(e_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wr_f);
    const wsg_f = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ @intCast(k_dim), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsg_f);

    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f, .bfloat16, st));
    var wr_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_bf);
    try mlx.check(mlx.mlx_astype(&wr_bf, wr_f, .bfloat16, st));
    var wsg_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_bf);
    try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f, .bfloat16, st));
    {
        const ev = [_]mlx.mlx_array{ x_bf, wr_bf, wsg_bf };
        const evv = mlx.mlx_vector_array_new_data(&ev, ev.len);
        defer _ = mlx.mlx_vector_array_free(evv);
        try mlx.check(mlx.mlx_eval(evv));
    }

    var fus = try moeRouterTopKGate(x_bf, wr_bf, wsg_bf, @intCast(topk), out_dt, st);
    defer fus.deinit();

    var rl_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rl_ref);
    try mlx.check(mlx.mlx_matmul(&rl_ref, x_bf, wr_bf, st));
    const rt_ref = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
        st,
        rl_ref,
        .{ .ctx = null },
        @intCast(topk),
        .softmax,
        true,
        1.0,
        out_dt,
        0,
        0,
        null,
    )) orelse return error.FusedRouterDeclined;
    defer _ = mlx.mlx_array_free(rt_ref.inds);
    defer _ = mlx.mlx_array_free(rt_ref.norm_scores);
    defer if (rt_ref.gate_logit.ctx != null) {
        _ = mlx.mlx_array_free(rt_ref.gate_logit);
    };
    var sg_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_ref);
    try mlx.check(mlx.mlx_matmul(&sg_ref, x_bf, wsg_bf, st));

    const ev_out = [_]mlx.mlx_array{ fus.inds_u32, fus.scores, fus.sg_logit, rt_ref.inds, rt_ref.norm_scores, sg_ref };
    const ev_v = mlx.mlx_vector_array_new_data(&ev_out, ev_out.len);
    defer _ = mlx.mlx_vector_array_free(ev_v);
    try mlx.check(mlx.mlx_eval(ev_v));

    var inds_g_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_g_i32);
    try mlx.check(mlx.mlx_astype(&inds_g_i32, fus.inds_u32, .int32, st));
    var inds_r_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_r_i32);
    try mlx.check(mlx.mlx_astype(&inds_r_i32, rt_ref.inds, .int32, st));
    try mlx.check(mlx.mlx_array_eval(inds_g_i32));
    try mlx.check(mlx.mlx_array_eval(inds_r_i32));
    const ig_ptr = mlx.mlx_array_data_int32(inds_g_i32).?;
    const ir_ptr = mlx.mlx_array_data_int32(inds_r_i32).?;
    for (0..m_rows * topk) |idx| {
        if (ig_ptr[idx] != ir_ptr[idx]) {
            std.debug.print("moeRouterTopKGate M={d} E={d} K={d} idx={d} mismatch: got={d} ref={d}\n", .{ m_rows, e_cnt, k_dim, idx, ig_ptr[idx], ir_ptr[idx] });
            return false;
        }
    }

    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..m_rows * topk) |idx| {
        const g = arrays.outAt(fus.scores, out_dt, idx);
        const r = arrays.outAt(rt_ref.norm_scores, out_dt, idx);
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const cos_sc = dot / (@sqrt(na * nb) + 1e-30);

    var sdot: f64 = 0.0;
    var sna: f64 = 0.0;
    var snb: f64 = 0.0;
    for (0..m_rows) |idx| {
        const g = arrays.outAt(fus.sg_logit, out_dt, idx);
        const r = arrays.outAt(sg_ref, .bfloat16, idx);
        sdot += g * r;
        sna += g * g;
        snb += r * r;
    }
    const cos_sg = sdot / (@sqrt(sna * snb) + 1e-30);
    if (!(cos_sc >= 0.99999 and cos_sg >= 0.99999)) {
        std.debug.print("moeRouterTopKGate M={d} E={d} K={d}: cos_sc={d:.7} cos_sg={d:.7} -> FAIL\n", .{ m_rows, e_cnt, k_dim, cos_sc, cos_sg });
        return false;
    }
    return true;
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

const SavedEnv = struct {
    name: [*:0]const u8,
    prev: ?[]u8,

    fn save(name: [*:0]const u8) !SavedEnv {
        const prev: ?[]u8 = if (std.c.getenv(name)) |v| blk: {
            const s = std.mem.span(v);
            const buf = try std.heap.c_allocator.alloc(u8, s.len + 1);
            @memcpy(buf[0..s.len], s);
            buf[s.len] = 0;
            break :blk buf;
        } else null;
        return .{ .name = name, .prev = prev };
    }

    fn restore(self: SavedEnv) void {
        if (self.prev) |p| {
            _ = setenv(self.name, @ptrCast(p.ptr), 1);
            std.heap.c_allocator.free(p);
        } else {
            _ = unsetenv(self.name);
        }
    }
};

fn checkFastPrefillAndSharedFuseParity(st: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;

    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_FAST_BM",
        "TNX_MOE_S1_FAST_BN",
        "TNX_MOE_S1_FAST_NSG",
        "TNX_MOE_S1_FAST_HALFREG",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
        "TNX_MOE_S1_P_TILEX",
        "TNX_MOE_S1_P_OVERLAP",
        "TNX_MOE_S1_SPLIT_BM128",
        "TNX_MOE_S1_SPLIT_MIN_PAIRS",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_FAST_BM",
        "TNX_MOE_S2_FAST_BM128",
        "TNX_MOE_S2_FAST_BN",
        "TNX_MOE_S2_FAST_NSG",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_SWQ_4ROW",
        "TNX_MOE_SWQ_FAST",
        "TNX_MOE_SWQ_RPS",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    var ok = true;
    const m_rows: usize = 77;
    const n_exp: usize = 16;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    const total_pairs = m_rows * topk;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xA868);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0xA869, true);
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xA86A);

    const sh_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(sh_buf);
    fillNormalBuf(sh_buf, 0xA86B, false);
    const gt_buf = try alloc.alloc(f32, m_rows);
    defer alloc.free(gt_buf);
    fillNormalBuf(gt_buf, 0xA86C, false);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();

    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const sc_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc_f32);
    var sc_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_bf);
    try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, st));

    const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(sh_f32);
    var sh_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sh_bf);
    try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

    const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{ @intCast(m_rows), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(gt_f32);
    var gt_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gt_bf);
    try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));

    var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();

    // Baseline Stage-1 & Stage-2
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
    _ = setenv("TNX_MOE_S1_FAST", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
    _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
    _ = setenv("TNX_MOE_S1_SPLIT_BM128", "0", 1);
    _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
    _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST_BM128", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "0", 1);
    _ = setenv("TNX_MOE_S2_NREP", "1", 1);
    _ = setenv("TNX_MOE_SWQ_4ROW", "0", 1);
    _ = unsetenv("TNX_MOE_S2_BM");
    _ = unsetenv("TNX_MOE_S2_BM_MIN_PAIRS");

    var qa_base = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
    defer qa_base.deinit();
    const y_s2_base_f32 = try coopGemmStage2ScatterB256Bm(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
    defer _ = mlx.mlx_array_free(y_s2_base_f32);
    const y_base_sh = try moeAddSharedGate(y_s2_base_f32, sh_bf, gt_bf, @intCast(m_rows), @intCast(k_dim), .bfloat16, st);
    defer _ = mlx.mlx_array_free(y_base_sh);
    const y_fin_sh = try moeFinalizeF32AddShared(y_s2_base_f32, sh_bf, gt_bf, @intCast(m_rows), @intCast(k_dim), .bfloat16, st);
    defer _ = mlx.mlx_array_free(y_fin_sh);
    try evalSlice(&[_]mlx.mlx_array{ y_s2_base_f32, y_base_sh, y_fin_sh });

    const ref_s2_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(ref_s2_v);
    const ref_sh_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(ref_sh_v);
    const got_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(got_v);
    for (0..m_rows * k_dim) |idx| {
        ref_s2_v[idx] = arrays.outAt(y_s2_base_f32, .float32, idx);
        ref_sh_v[idx] = arrays.outAt(y_base_sh, .bfloat16, idx);
        got_v[idx] = arrays.outAt(y_fin_sh, .bfloat16, idx);
    }
    if (relL2Slice(got_v, ref_sh_v) > 5e-3) {
        std.debug.print("moeFinalizeF32AddShared parity FAIL rel_l2={e:.3}\n", .{relL2Slice(got_v, ref_sh_v)});
        ok = false;
    }

    // 1. S1_FAST parity across fast tile configs
    const S1Cfg = struct { bm: [*:0]const u8, bn: [*:0]const u8, nsg: [*:0]const u8, hr: [*:0]const u8 };
    const s1_cfgs = [_]S1Cfg{
        .{ .bm = "64", .bn = "128", .nsg = "16", .hr = "1" },
        .{ .bm = "32", .bn = "128", .nsg = "8", .hr = "1" },
        .{ .bm = "64", .bn = "128", .nsg = "8", .hr = "0" },
        .{ .bm = "32", .bn = "256", .nsg = "8", .hr = "1" },
    };
    _ = setenv("TNX_MOE_S1_FAST", "1", 1);
    for (s1_cfgs) |cfg| {
        _ = setenv("TNX_MOE_S1_FAST_BM", cfg.bm, 1);
        _ = setenv("TNX_MOE_S1_FAST_BN", cfg.bn, 1);
        _ = setenv("TNX_MOE_S1_FAST_NSG", cfg.nsg, 1);
        _ = setenv("TNX_MOE_S1_FAST_HALFREG", cfg.hr, 1);
        var qa_fast = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_fast.deinit();
        const y_s1f = try coopGemmStage2ScatterB256Bm(qa_fast.q, weights.w_dn, qa_fast.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_s1f);
        try mlx.check(mlx.mlx_array_eval(y_s1f));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_s1f, .float32, idx);
        const l2 = relL2Slice(got_v, ref_s2_v);
        if (l2 > 1e-2) {
            std.debug.print("TNX_MOE_S1_FAST (BM={s},BN={s},NSG={s},HR={s}) rel_l2={e:.3} -> FAIL\n", .{ cfg.bm, cfg.bn, cfg.nsg, cfg.hr, l2 });
            ok = false;
        }
    }
    _ = setenv("TNX_MOE_S1_FAST", "0", 1);

    // 2. S2_FAST parity across fast tile configs
    const S2Cfg = struct { bm: [*:0]const u8, bn: [*:0]const u8, nsg: [*:0]const u8 };
    const s2_cfgs = [_]S2Cfg{
        .{ .bm = "64", .bn = "64", .nsg = "4" },
        .{ .bm = "64", .bn = "64", .nsg = "8" },
        .{ .bm = "32", .bn = "64", .nsg = "4" },
        .{ .bm = "32", .bn = "128", .nsg = "8" },
    };
    _ = setenv("TNX_MOE_S2_FAST", "1", 1);
    for (s2_cfgs) |cfg| {
        _ = setenv("TNX_MOE_S2_FAST_BM", cfg.bm, 1);
        _ = setenv("TNX_MOE_S2_FAST_BN", cfg.bn, 1);
        _ = setenv("TNX_MOE_S2_FAST_NSG", cfg.nsg, 1);
        const y_s2f = try coopGemmStage2ScatterB256Bm(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_s2f);
        try mlx.check(mlx.mlx_array_eval(y_s2f));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_s2f, .float32, idx);
        const l2 = relL2Slice(got_v, ref_s2_v);
        if (l2 > 5e-4) {
            std.debug.print("TNX_MOE_S2_FAST (BM={s},BN={s},NSG={s}) rel_l2={e:.3} -> FAIL\n", .{ cfg.bm, cfg.bn, cfg.nsg, l2 });
            ok = false;
        }
    }

    // 3. coopGemmStage2ScatterB256BmWithShared parity (atomic S2_FAST=1 and no-atomic S2_NO_ATOMIC=1)
    _ = setenv("TNX_MOE_S2_FAST_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_FAST_BN", "64", 1);
    _ = setenv("TNX_MOE_S2_FAST_NSG", "4", 1);
    for ([_][*:0]const u8{ "0", "1" }) |na_val| {
        _ = setenv("TNX_MOE_S2_NO_ATOMIC", na_val, 1);
        const y_sh_fus = try coopGemmStage2ScatterB256BmWithShared(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, sh_bf, gt_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
        defer _ = mlx.mlx_array_free(y_sh_fus);
        try mlx.check(mlx.mlx_array_eval(y_sh_fus));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_sh_fus, .bfloat16, idx);
        const l2 = relL2Slice(got_v, ref_sh_v);
        if (l2 > 5e-3) {
            std.debug.print("coopGemmStage2ScatterB256BmWithShared (NO_ATOMIC={s}) rel_l2={e:.3} -> FAIL\n", .{ na_val, l2 });
            ok = false;
        }
    }
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);

    // 3b. S1_SPLIT (BM64 TILEX=0) & S1_SPLIT_BM128 parity (with EXPERT_PERSIST=0 and P_OVERLAP=0/1)
    const S1SplitCfg = struct { bm128: [*:0]const u8, min_pairs: [*:0]const u8, overlap: [*:0]const u8 };
    const s1_split_cfgs = [_]S1SplitCfg{
        .{ .bm128 = "0", .min_pairs = "32768", .overlap = "0" },
        .{ .bm128 = "0", .min_pairs = "32768", .overlap = "1" },
        .{ .bm128 = "1", .min_pairs = "0", .overlap = "0" },
        .{ .bm128 = "1", .min_pairs = "0", .overlap = "1" },
        .{ .bm128 = "1", .min_pairs = "999999", .overlap = "1" },
    };
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
    _ = setenv("TNX_MOE_S1_P_TILEX", "0", 1);
    for (s1_split_cfgs) |scfg| {
        _ = setenv("TNX_MOE_S1_SPLIT_BM128", scfg.bm128, 1);
        _ = setenv("TNX_MOE_S1_SPLIT_MIN_PAIRS", scfg.min_pairs, 1);
        _ = setenv("TNX_MOE_S1_P_OVERLAP", scfg.overlap, 1);
        var qa_sp = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_sp.deinit();
        const y_sp = try coopGemmStage2ScatterB256Bm(qa_sp.q, weights.w_dn, qa_sp.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_sp);
        try mlx.check(mlx.mlx_array_eval(y_sp));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_sp, .float32, idx);
        const l2 = relL2Slice(got_v, ref_s2_v);
        if (l2 > 1e-2) {
            std.debug.print("TNX_MOE_S1_SPLIT (BM128={s},MIN={s},OVERLAP={s}) rel_l2={e:.3} -> FAIL\n", .{ scfg.bm128, scfg.min_pairs, scfg.overlap, l2 });
            ok = false;
        }
    }
    // Verify TNX_MOE_S1_SPLIT_MAX_PAIRS parity both above (split) and below (fused MODE 20 fallback) total_pairs=616.
    for ([_][*:0]const u8{ "1024", "500" }) |max_p| {
        _ = setenv("TNX_MOE_S1_SPLIT_MAX_PAIRS", max_p, 1);
        var qa_mp = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_mp.deinit();
        const y_mp = try coopGemmStage2ScatterB256Bm(qa_mp.q, weights.w_dn, qa_mp.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_mp);
        try mlx.check(mlx.mlx_array_eval(y_mp));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_mp, .float32, idx);
        const l2 = relL2Slice(got_v, ref_s2_v);
        if (l2 > 1e-2) {
            std.debug.print("TNX_MOE_S1_SPLIT_MAX_PAIRS={s} rel_l2={e:.3} -> FAIL\n", .{ max_p, l2 });
            ok = false;
        }
    }
    _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
    _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_BM128", "0", 1);
    _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
    _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_MIN_PAIRS", "32768", 1);

    // 3c. S2_FAST_BM128 parity (and min_pairs fallback + shared fuse)
    _ = setenv("TNX_MOE_S2_FAST", "1", 1);
    _ = setenv("TNX_MOE_S2_FAST_BM128", "1", 1);
    for ([_][*:0]const u8{ "0", "999999" }) |mp_val| {
        _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", mp_val, 1);
        const y_s2b = try coopGemmStage2ScatterB256Bm(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_s2b);
        try mlx.check(mlx.mlx_array_eval(y_s2b));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_s2b, .float32, idx);
        const l2 = relL2Slice(got_v, ref_s2_v);
        if (l2 > 5e-4) {
            std.debug.print("TNX_MOE_S2_FAST_BM128 (MIN_PAIRS={s}) rel_l2={e:.3} -> FAIL\n", .{ mp_val, l2 });
            ok = false;
        }
    }
    _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
    const y_s2b_sh = try coopGemmStage2ScatterB256BmWithShared(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, sh_bf, gt_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
    defer _ = mlx.mlx_array_free(y_s2b_sh);
    try mlx.check(mlx.mlx_array_eval(y_s2b_sh));
    for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_s2b_sh, .bfloat16, idx);
    if (relL2Slice(got_v, ref_sh_v) > 5e-3) {
        std.debug.print("TNX_MOE_S2_FAST_BM128 WithShared rel_l2={e:.3} -> FAIL\n", .{relL2Slice(got_v, ref_sh_v)});
        ok = false;
    }
    _ = setenv("TNX_MOE_S2_FAST_BM128", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);

    // 3d. SWQ_4ROW parity vs baseline MODE 3 (including non-multiple-of-4 rows M=77 and M=616)
    _ = setenv("TNX_MOE_SWQ_FAST", "0", 1);
    const fmt_swq = bf64.Format.hint8(inter).?;
    const nb_swq = @divExact(inter, 256);
    for ([_]usize{ 77, 616 }) |swq_rows| {
        const swq_buf = try alloc.alloc(f32, swq_rows * 2 * inter);
        defer alloc.free(swq_buf);
        fillNormalBuf(swq_buf, 0x7700 + swq_rows, false);
        const swq_f32 = mlx.mlx_array_new_data(swq_buf.ptr, &[_]c_int{ @intCast(swq_rows), @intCast(2 * inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(swq_f32);
        var swq_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(swq_bf);
        try mlx.check(mlx.mlx_astype(&swq_bf, swq_f32, .bfloat16, st));

        _ = setenv("TNX_MOE_SWQ_4ROW", "0", 1);
        var q_swq_ref = try swigluQuantHint8(swq_bf, fmt_swq, st);
        defer q_swq_ref.deinit();
        _ = setenv("TNX_MOE_SWQ_4ROW", "1", 1);
        var q_swq_4r = try swigluQuantHint8(swq_bf, fmt_swq, st);
        defer q_swq_4r.deinit();
        try evalSlice(&[_]mlx.mlx_array{ q_swq_ref.q, q_swq_ref.s, q_swq_4r.q, q_swq_4r.s });

        const ref_q_i32 = try readInt8AsI32(q_swq_ref.q, swq_rows * inter, st);
        defer alloc.free(ref_q_i32);
        const got_q_i32 = try readInt8AsI32(q_swq_4r.q, swq_rows * inter, st);
        defer alloc.free(got_q_i32);
        const ref_s_ptr = (mlx.mlx_array_data_float32(q_swq_ref.s) orelse return error.NoHostData)[0 .. swq_rows * nb_swq];
        const got_s_ptr = (mlx.mlx_array_data_float32(q_swq_4r.s) orelse return error.NoHostData)[0 .. swq_rows * nb_swq];
        var q_mismatch: usize = 0;
        for (got_q_i32, ref_q_i32) |gq, rq| {
            if (@abs(gq - rq) > 0) q_mismatch += 1;
        }
        var s_mismatch: usize = 0;
        for (got_s_ptr, ref_s_ptr) |gs, rs| {
            if (@abs(gs - rs) > 1e-6 * @max(@abs(rs), 1.0)) s_mismatch += 1;
        }
        if (q_mismatch != 0 or s_mismatch != 0) {
            std.debug.print("TNX_MOE_SWQ_4ROW M={d}: q_bad={d} s_bad={d} -> FAIL\n", .{ swq_rows, q_mismatch, s_mismatch });
            ok = false;
        }
    }
    _ = setenv("TNX_MOE_SWQ_4ROW", "0", 1);

    // 3e. SWQ_FAST parity vs baseline MODE 3 across RPS={1,2,4,8}, M={77,616,1025}, bf16/f16
    for ([_]usize{ 77, 616, 1025 }) |fast_rows| {
        const fast_buf = try alloc.alloc(f32, fast_rows * 2 * inter);
        defer alloc.free(fast_buf);
        fillNormalBuf(fast_buf, 0x8800 + fast_rows, false);
        const fast_f32 = mlx.mlx_array_new_data(fast_buf.ptr, &[_]c_int{ @intCast(fast_rows), @intCast(2 * inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(fast_f32);
        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |dt_case| {
            var fast_in = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fast_in);
            try mlx.check(mlx.mlx_astype(&fast_in, fast_f32, dt_case, st));

            _ = setenv("TNX_MOE_SWQ_FAST", "0", 1);
            var q_fast_ref = try swigluQuantHint8(fast_in, fmt_swq, st);
            defer q_fast_ref.deinit();
            try evalSlice(&[_]mlx.mlx_array{ q_fast_ref.q, q_fast_ref.s });
            const ref_fast_q = try readInt8AsI32(q_fast_ref.q, fast_rows * inter, st);
            defer alloc.free(ref_fast_q);
            const ref_fast_s = (mlx.mlx_array_data_float32(q_fast_ref.s) orelse return error.NoHostData)[0 .. fast_rows * nb_swq];

            for ([_][*:0]const u8{ "1", "2", "4", "8" }) |rps_str| {
                _ = setenv("TNX_MOE_SWQ_FAST", "1", 1);
                _ = setenv("TNX_MOE_SWQ_RPS", rps_str, 1);
                var q_fast_got = try swigluQuantHint8(fast_in, fmt_swq, st);
                defer q_fast_got.deinit();
                try evalSlice(&[_]mlx.mlx_array{ q_fast_got.q, q_fast_got.s });

                const got_fast_q = try readInt8AsI32(q_fast_got.q, fast_rows * inter, st);
                defer alloc.free(got_fast_q);
                const got_fast_s = (mlx.mlx_array_data_float32(q_fast_got.s) orelse return error.NoHostData)[0 .. fast_rows * nb_swq];

                var max_q_diff: u32 = 0;
                for (got_fast_q, ref_fast_q) |gq, rq| {
                    max_q_diff = @max(max_q_diff, @abs(gq - rq));
                }
                var max_s_rel: f64 = 0.0;
                var non_finite = false;
                for (got_fast_s, ref_fast_s) |gs, rs| {
                    if (!std.math.isFinite(gs)) {
                        non_finite = true;
                    } else {
                        max_s_rel = @max(max_s_rel, @as(f64, @abs(gs - rs)) / @as(f64, @max(@abs(rs), 1e-20)));
                    }
                }
                if (non_finite or max_q_diff > 1 or max_s_rel > 1e-3) {
                    std.debug.print("TNX_MOE_SWQ_FAST M={d} dt={s} RPS={s}: max_q_diff={d} max_s_rel={e:.3} non_finite={} -> FAIL\n", .{
                        fast_rows, @tagName(dt_case), rps_str, max_q_diff, max_s_rel, non_finite,
                    });
                    ok = false;
                }
            }
        }
    }
    _ = setenv("TNX_MOE_SWQ_FAST", "0", 1);
    _ = unsetenv("TNX_MOE_SWQ_RPS");

    // 4. Optional S=8192 microbench (TNX_MOE_BENCH=1)
    if (std.c.getenv("TNX_MOE_BENCH") != null) {
        const bm_rows: usize = 8192;
        const bn_exp: usize = 256;
        const b_pairs = bm_rows * topk;
        var bw = try makeRandomMoeWeights(bn_exp, k_dim, inter, 0xB8192);
        defer bw.deinit();
        const bx_buf = try alloc.alloc(f32, bm_rows * k_dim);
        defer alloc.free(bx_buf);
        fillNormalBuf(bx_buf, 0xB8193, true);
        const bi_buf = try alloc.alloc(u32, b_pairs);
        defer alloc.free(bi_buf);
        const bs_buf = try alloc.alloc(f32, b_pairs);
        defer alloc.free(bs_buf);
        fillRouting(bi_buf, bs_buf, bm_rows, topk, bn_exp, 0xB8194);
        const bsh_buf = try alloc.alloc(f32, bm_rows * k_dim);
        defer alloc.free(bsh_buf);
        fillNormalBuf(bsh_buf, 0xB8195, false);
        const bgt_buf = try alloc.alloc(f32, bm_rows);
        defer alloc.free(bgt_buf);
        fillNormalBuf(bgt_buf, 0xB8196, false);

        const bx_f32 = mlx.mlx_array_new_data(bx_buf.ptr, &[_]c_int{ @intCast(bm_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(bx_f32);
        var bx_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bx_bf);
        try mlx.check(mlx.mlx_astype(&bx_bf, bx_f32, .bfloat16, st));
        var bxq = try root.quantizeI8(bx_bf, bf64.Format.hint8(k_dim).?, .x, st);
        defer bxq.deinit();
        const bi_arr = mlx.mlx_array_new_data(bi_buf.ptr, &[_]c_int{@intCast(b_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(bi_arr);
        const bs_f32 = mlx.mlx_array_new_data(bs_buf.ptr, &[_]c_int{ @intCast(bm_rows), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(bs_f32);
        var bs_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bs_bf);
        try mlx.check(mlx.mlx_astype(&bs_bf, bs_f32, .bfloat16, st));
        const bsh_f32 = mlx.mlx_array_new_data(bsh_buf.ptr, &[_]c_int{ @intCast(bm_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(bsh_f32);
        var bsh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bsh_bf);
        try mlx.check(mlx.mlx_astype(&bsh_bf, bsh_f32, .bfloat16, st));
        const bgt_f32 = mlx.mlx_array_new_data(bgt_buf.ptr, &[_]c_int{ @intCast(bm_rows), 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(bgt_f32);
        var bgt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bgt_bf);
        try mlx.check(mlx.mlx_astype(&bgt_bf, bgt_f32, .bfloat16, st));
        var brt = try moeRouteTilesB256Bm(bi_arr, @intCast(b_pairs), @intCast(bn_exp), @intCast(topk), 64, st);
        defer brt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ bxq.q, bxq.s, bw.w_gu, bw.ws_gu, bw.w_dn, bw.ws_dn, bs_bf, bsh_bf, bgt_bf, brt.tiles, brt.count, brt.rmap, brt.order });

        const iters: usize = 3;
        _ = setenv("TNX_MOE_S1_FAST", "1", 1);
        _ = setenv("TNX_MOE_S1_FAST_BM", "64", 1);
        _ = setenv("TNX_MOE_S1_FAST_BN", "128", 1);
        _ = setenv("TNX_MOE_S1_FAST_NSG", "16", 1);
        _ = setenv("TNX_MOE_S1_FAST_HALFREG", "1", 1);
        var qw = try coopGemmStage1SwigluQuantB256Bm(bxq.q, bw.w_gu, bxq.s, bw.ws_gu, brt.tiles, brt.count, brt.rmap, @intCast(b_pairs), brt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        try evalSlice(&[_]mlx.mlx_array{ qw.q, qw.s });
        var bqa_ref = try coopGemmStage1SwigluQuantB256Bm(bxq.q, bw.w_gu, bxq.s, bw.ws_gu, brt.tiles, brt.count, brt.rmap, @intCast(b_pairs), brt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        try evalSlice(&[_]mlx.mlx_array{ bqa_ref.q, bqa_ref.s });
        defer bqa_ref.deinit();
        qw.deinit();

        var q_arr: [3]QuantI8 = undefined;
        var q_ev: [6]mlx.mlx_array = @splat(.{ .ctx = null });
        const ts1 = nowNs();
        for (0..iters) |i| {
            q_arr[i] = try coopGemmStage1SwigluQuantB256Bm(bxq.q, bw.w_gu, bxq.s, bw.ws_gu, brt.tiles, brt.count, brt.rmap, @intCast(b_pairs), brt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            q_ev[i * 2 + 0] = q_arr[i].q;
            q_ev[i * 2 + 1] = q_arr[i].s;
        }
        try evalSlice(&q_ev);
        const ms_s1_fast = @as(f64, @floatFromInt(nowNs() - ts1)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
        for (0..iters) |i| q_arr[i].deinit();

        _ = setenv("TNX_MOE_S2_FAST", "1", 1);
        _ = setenv("TNX_MOE_S2_FAST_BM", "64", 1);
        _ = setenv("TNX_MOE_S2_FAST_BN", "64", 1);
        _ = setenv("TNX_MOE_S2_FAST_NSG", "4", 1);
        const s2w = try coopGemmStage2ScatterB256BmWithShared(bqa_ref.q, bw.w_dn, bqa_ref.s, bw.ws_dn, brt.tiles, brt.count, brt.order, bs_bf, bsh_bf, bgt_bf, @intCast(b_pairs), brt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(bm_rows), @intCast(topk), .bfloat16, 64, st);
        try mlx.check(mlx.mlx_array_eval(s2w));
        _ = mlx.mlx_array_free(s2w);

        var s2_ev: [3]mlx.mlx_array = @splat(.{ .ctx = null });
        const ts2 = nowNs();
        for (0..iters) |i| {
            s2_ev[i] = try coopGemmStage2ScatterB256BmWithShared(bqa_ref.q, bw.w_dn, bqa_ref.s, bw.ws_dn, brt.tiles, brt.count, brt.order, bs_bf, bsh_bf, bgt_bf, @intCast(b_pairs), brt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(bm_rows), @intCast(topk), .bfloat16, 64, st);
        }
        try evalSlice(&s2_ev);
        const ms_s2_fast = @as(f64, @floatFromInt(nowNs() - ts2)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
        for (s2_ev) |a| _ = mlx.mlx_array_free(a);
        std.debug.print("  [TNX_MOE_BENCH] S=8192 FAST: S1_FAST={d:.3}ms ({d:.2} TF/s) S2_FAST+FUSE_SHARED={d:.3}ms ({d:.2} TF/s)\n", .{
            ms_s1_fast, 0.274877906944 / (ms_s1_fast / 1000.0), ms_s2_fast, 0.137438953472 / (ms_s2_fast / 1000.0),
        });

        // Wave 72B bench: S1_SPLIT (BM64 TILEX=0), S1_SPLIT_BM128, S2_FAST_BM128, SWQ_4ROW
        _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = setenv("TNX_MOE_S1_FAST", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
        _ = setenv("TNX_MOE_S1_P_TILEX", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT_MIN_PAIRS", "32768", 1);

        const SplitBenchArm = struct { label: []const u8, bm128: [*:0]const u8, overlap: [*:0]const u8 };
        const split_arms = [_]SplitBenchArm{
            .{ .label = "S1_SPLIT_BM64_OV0", .bm128 = "0", .overlap = "0" },
            .{ .label = "S1_SPLIT_BM64_OV1", .bm128 = "0", .overlap = "1" },
            .{ .label = "S1_SPLIT_BM128_OV0", .bm128 = "1", .overlap = "0" },
            .{ .label = "S1_SPLIT_BM128_OV1", .bm128 = "1", .overlap = "1" },
        };
        for (split_arms) |arm| {
            _ = setenv("TNX_MOE_S1_SPLIT_BM128", arm.bm128, 1);
            _ = setenv("TNX_MOE_S1_P_OVERLAP", arm.overlap, 1);
            var q_warm = try coopGemmStage1SwigluQuantB256Bm(bxq.q, bw.w_gu, bxq.s, bw.ws_gu, brt.tiles, brt.count, brt.rmap, @intCast(b_pairs), brt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            try evalSlice(&[_]mlx.mlx_array{ q_warm.q, q_warm.s });
            q_warm.deinit();

            var qa_b: [3]QuantI8 = undefined;
            var qev_b: [6]mlx.mlx_array = @splat(.{ .ctx = null });
            const t_sp = nowNs();
            for (0..iters) |i| {
                qa_b[i] = try coopGemmStage1SwigluQuantB256Bm(bxq.q, bw.w_gu, bxq.s, bw.ws_gu, brt.tiles, brt.count, brt.rmap, @intCast(b_pairs), brt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
                qev_b[i * 2 + 0] = qa_b[i].q;
                qev_b[i * 2 + 1] = qa_b[i].s;
            }
            try evalSlice(&qev_b);
            const ms_sp = @as(f64, @floatFromInt(nowNs() - t_sp)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| qa_b[i].deinit();
            std.debug.print("  [TNX_MOE_BENCH] S=8192 {s}: {d:.3}ms ({d:.2} TF/s)\n", .{
                arm.label, ms_sp, 0.274877906944 / (ms_sp / 1000.0),
            });
        }
        _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT_BM128", "0", 1);
        _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
        _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);

        _ = setenv("TNX_MOE_S2_FAST", "1", 1);
        _ = setenv("TNX_MOE_S2_FAST_BM128", "1", 1);
        _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
        _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
        const s2b_w = try coopGemmStage2ScatterB256BmWithShared(bqa_ref.q, bw.w_dn, bqa_ref.s, bw.ws_dn, brt.tiles, brt.count, brt.order, bs_bf, bsh_bf, bgt_bf, @intCast(b_pairs), brt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(bm_rows), @intCast(topk), .bfloat16, 64, st);
        try mlx.check(mlx.mlx_array_eval(s2b_w));
        _ = mlx.mlx_array_free(s2b_w);

        var s2b_ev: [3]mlx.mlx_array = @splat(.{ .ctx = null });
        const ts2b = nowNs();
        for (0..iters) |i| {
            s2b_ev[i] = try coopGemmStage2ScatterB256BmWithShared(bqa_ref.q, bw.w_dn, bqa_ref.s, bw.ws_dn, brt.tiles, brt.count, brt.order, bs_bf, bsh_bf, bgt_bf, @intCast(b_pairs), brt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(bm_rows), @intCast(topk), .bfloat16, 64, st);
        }
        try evalSlice(&s2b_ev);
        const ms_s2b = @as(f64, @floatFromInt(nowNs() - ts2b)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
        for (s2b_ev) |a| _ = mlx.mlx_array_free(a);
        std.debug.print("  [TNX_MOE_BENCH] S=8192 S2_FAST_BM128+FUSE_SHARED: {d:.3}ms ({d:.2} TF/s)\n", .{
            ms_s2b, 0.137438953472 / (ms_s2b / 1000.0),
        });
        _ = setenv("TNX_MOE_S2_FAST_BM128", "0", 1);
        _ = setenv("TNX_MOE_S2_FAST", "0", 1);

        const by1_buf = try alloc.alloc(f32, b_pairs * 2 * inter);
        defer alloc.free(by1_buf);
        fillNormalBuf(by1_buf, 0xB8197, false);
        const by1_f32 = mlx.mlx_array_new_data(by1_buf.ptr, &[_]c_int{ @intCast(b_pairs), @intCast(2 * inter) }, 2, .float32);
        defer _ = mlx.mlx_array_free(by1_f32);
        var by1_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(by1_bf);
        try mlx.check(mlx.mlx_astype(&by1_bf, by1_f32, .bfloat16, st));
        try mlx.check(mlx.mlx_array_eval(by1_bf));
        const fmt_b = bf64.Format.hint8(inter).?;
        for ([_][*:0]const u8{ "0", "1" }) |swq_flag| {
            _ = setenv("TNX_MOE_SWQ_FAST", "0", 1);
            _ = setenv("TNX_MOE_SWQ_4ROW", swq_flag, 1);
            var sw_w = try swigluQuantHint8(by1_bf, fmt_b, st);
            try evalSlice(&[_]mlx.mlx_array{ sw_w.q, sw_w.s });
            sw_w.deinit();

            var sw_b: [3]QuantI8 = undefined;
            var sw_ev: [6]mlx.mlx_array = @splat(.{ .ctx = null });
            const t_swq = nowNs();
            for (0..iters) |i| {
                sw_b[i] = try swigluQuantHint8(by1_bf, fmt_b, st);
                sw_ev[i * 2 + 0] = sw_b[i].q;
                sw_ev[i * 2 + 1] = sw_b[i].s;
            }
            try evalSlice(&sw_ev);
            const ms_swq = @as(f64, @floatFromInt(nowNs() - t_swq)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| sw_b[i].deinit();
            std.debug.print("  [TNX_MOE_BENCH] S=8192 SWQ (4ROW={s}): {d:.3}ms ({d:.1} GB/s)\n", .{
                swq_flag, ms_swq, 0.168296448 / (ms_swq / 1000.0),
            });
        }
        _ = setenv("TNX_MOE_SWQ_4ROW", "0", 1);
        for ([_][*:0]const u8{ "1", "2", "4", "8" }) |rps_str| {
            _ = setenv("TNX_MOE_SWQ_FAST", "1", 1);
            _ = setenv("TNX_MOE_SWQ_RPS", rps_str, 1);
            var sw_fw = try swigluQuantHint8(by1_bf, fmt_b, st);
            try evalSlice(&[_]mlx.mlx_array{ sw_fw.q, sw_fw.s });
            sw_fw.deinit();

            var sw_fb: [3]QuantI8 = undefined;
            var sw_fev: [6]mlx.mlx_array = @splat(.{ .ctx = null });
            const t_swqf = nowNs();
            for (0..iters) |i| {
                sw_fb[i] = try swigluQuantHint8(by1_bf, fmt_b, st);
                sw_fev[i * 2 + 0] = sw_fb[i].q;
                sw_fev[i * 2 + 1] = sw_fb[i].s;
            }
            try evalSlice(&sw_fev);
            const ms_swqf = @as(f64, @floatFromInt(nowNs() - t_swqf)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| sw_fb[i].deinit();
            std.debug.print("  [TNX_MOE_BENCH] S=8192 SWQ_FAST (RPS={s}): {d:.3}ms ({d:.1} GB/s)\n", .{
                rps_str, ms_swqf, 0.168296448 / (ms_swqf / 1000.0),
            });
        }
        _ = setenv("TNX_MOE_SWQ_FAST", "0", 1);
        _ = unsetenv("TNX_MOE_SWQ_RPS");
    }

    return ok;
}

fn checkResidentPrefillParity(st: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;

    const env_names = [_][*:0]const u8{
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_RES_TILES",
        "TNX_MOE_S1_RES_BM",
        "TNX_MOE_S1_RES_BN",
        "TNX_MOE_S1_RES_NSG",
        "TNX_MOE_S1_RES_BATCH",
        "TNX_MOE_S1_RES_HALFREG",
        "TNX_MOE_S1_RES_OT_ROWS",
        "TNX_MOE_S1_RES_SGB",
        "TNX_MOE_S1_RES_TILEX",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_NO_ATOMIC",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    const ResCfg = struct {
        bm: [*:0]const u8,
        bn: [*:0]const u8,
        nsg: [*:0]const u8,
        batch: [*:0]const u8,
        hr: [*:0]const u8,
        tiles: [*:0]const u8,
    };
    const res_cfgs = [_]ResCfg{
        .{ .bm = "32", .bn = "256", .nsg = "16", .batch = "2", .hr = "0", .tiles = "4" },
        .{ .bm = "64", .bn = "256", .nsg = "16", .batch = "1", .hr = "0", .tiles = "4" },
        .{ .bm = "32", .bn = "256", .nsg = "8", .batch = "1", .hr = "0", .tiles = "4" },
        .{ .bm = "32", .bn = "128", .nsg = "16", .batch = "4", .hr = "0", .tiles = "4" },
        .{ .bm = "32", .bn = "256", .nsg = "8", .batch = "1", .hr = "1", .tiles = "4" },
        .{ .bm = "64", .bn = "128", .nsg = "16", .batch = "1", .hr = "1", .tiles = "4" },
    };

    const Case = struct { m_rows: usize, n_exp: usize, seed: u64 };
    const cases = [_]Case{
        .{ .m_rows = 17, .n_exp = 16, .seed = 0xD1017 },
        .{ .m_rows = 64, .n_exp = 16, .seed = 0xD1064 },
        .{ .m_rows = 256, .n_exp = 256, .seed = 0xD1256 },
        .{ .m_rows = 1024, .n_exp = 256, .seed = 0xD2024 },
    };

    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    var ok = true;

    for (cases) |cs| {
        const m_rows = cs.m_rows;
        const n_exp = cs.n_exp;
        const total_pairs = m_rows * topk;

        var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, cs.seed);
        defer weights.deinit();

        const x_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, cs.seed + 1, true);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, cs.seed + 2);

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
        var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
        defer xq.deinit();

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const sc_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc_f32);
        var sc_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_bf);
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, st));

        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
        defer rt.deinit();

        _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
        _ = setenv("TNX_MOE_S1_FAST", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
        _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
        _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
        _ = setenv("TNX_MOE_S2_FAST", "0", 1);
        _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);

        var qa_ref = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_ref.deinit();
        const y_ref = try coopGemmStage2ScatterB256Bm(qa_ref.q, weights.w_dn, qa_ref.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_ref);
        try mlx.check(mlx.mlx_array_eval(y_ref));

        const ref_v = try alloc.alloc(f64, m_rows * k_dim);
        defer alloc.free(ref_v);
        const got_v = try alloc.alloc(f64, m_rows * k_dim);
        defer alloc.free(got_v);
        for (0..m_rows * k_dim) |idx| ref_v[idx] = arrays.outAt(y_ref, .float32, idx);

        _ = setenv("TNX_MOE_S1_RESIDENT", "1", 1);
        for (res_cfgs) |rcfg| {
            _ = setenv("TNX_MOE_S1_RES_BM", rcfg.bm, 1);
            _ = setenv("TNX_MOE_S1_RES_BN", rcfg.bn, 1);
            _ = setenv("TNX_MOE_S1_RES_NSG", rcfg.nsg, 1);
            _ = setenv("TNX_MOE_S1_RES_BATCH", rcfg.batch, 1);
            _ = setenv("TNX_MOE_S1_RES_HALFREG", rcfg.hr, 1);
            _ = setenv("TNX_MOE_S1_RES_TILES", rcfg.tiles, 1);
            var qa_res = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            defer qa_res.deinit();
            const y_res = try coopGemmStage2ScatterB256Bm(qa_res.q, weights.w_dn, qa_res.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
            defer _ = mlx.mlx_array_free(y_res);
            try mlx.check(mlx.mlx_array_eval(y_res));
            for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_res, .float32, idx);
            const l2 = relL2Slice(got_v, ref_v);
            if (!std.math.isFinite(l2) or l2 > 1e-2) {
                std.debug.print("TNX_MOE_S1_RESIDENT M={d} E={d} (BM={s},BN={s},NSG={s},BATCH={s},HR={s}) rel_l2={e:.3} -> FAIL\n", .{ m_rows, n_exp, rcfg.bm, rcfg.bn, rcfg.nsg, rcfg.batch, rcfg.hr, l2 });
                ok = false;
            }
        }
    }
    return ok;
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// Runs parity tests comparing all fused MoE kernels (`coopGemmStage1SwigluQuantB256`, `swigluQuantHint8`,
/// `coopGemmStage2ScatterB256`, `moeGemvStage1SwigluRot`, `moeGemvStage2WeightedSum`) against the unfused
/// `hint8_moe` + `quantizeI8` reference on `M = 1, 4, 32`.
pub fn runParityTests(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    var ok = true;

    for ([_]usize{ 1, 3, 5, 8 }) |m_rows| {
        ok = (try checkRouterTopKGateParity(m_rows, 2048, 16, 8, .bfloat16, 0xFC00 + m_rows, st)) and ok;
        ok = (try checkRouterTopKGateParity(m_rows, 2048, 256, 8, .bfloat16, 0xFD00 + m_rows, st)) and ok;
    }
    ok = (try checkRouterTopKGateParity(3, 1024, 64, 4, .float32, 0xFE01, st)) and ok;
    ok = (try checkRouterTopKGateParity(2, 512, 300, 8, .bfloat16, 0xFE02, st)) and ok;

    for ([_]usize{ 17, 32, 64, 77, 256 }) |m_rows| {
        ok = (try checkDenseStage1Parity(m_rows, 2048, 512, 0xFB00 + m_rows, st)) and ok;
        ok = (try checkRouterTopKGatePrefillParity(m_rows, 2048, 256, 8, .bfloat16, "16", "8", "0", 0xFE10 + m_rows, st)) and ok;
        ok = (try checkRouterTopKGatePrefillParity(m_rows, 2048, 256, 8, .bfloat16, "32", "8", "0", 0xFE20 + m_rows, st)) and ok;
    }
    ok = (try checkRouterTopKGatePrefillParity(77, 2048, 256, 8, .bfloat16, "16", "8", "1", 0xFE31, st)) and ok;
    ok = (try checkRouterTopKGatePrefillParity(77, 2048, 256, 8, .bfloat16, "32", "16", "0", 0xFE32, st)) and ok;
    ok = (try checkRouterTopKGatePrefillParity(33, 512, 16, 4, .float32, "16", "8", "0", 0xFE33, st)) and ok;
    ok = (try checkRouterTopKGatePrefillParity(64, 1024, 200, 8, .bfloat16, "16", "8", "0", 0xFE34, st)) and ok;
    ok = (try checkRouterTopKGatePrefillI8All(st)) and ok;
    ok = (try checkDenseStage1Parity(64, 512, 256, 0xFB99, st)) and ok;
    ok = (try checkDenseStage1FastParity(st)) and ok;

    ok = (try checkDecodeSharedParity(st)) and ok;

    ok = (try checkRouteTilesParity(64, 128, 8, false, 0xF001, st)) and ok;
    ok = (try checkRouteTilesParity(256, 256, 8, true, 0xF011, st)) and ok;
    ok = (try checkRouteTilesParity(2048, 128, 8, false, 0xF002, st)) and ok;
    ok = (try checkRouteTilesParity(2048, 256, 8, true, 0xF012, st)) and ok;
    ok = (try checkRouteTilesParity(8192, 128, 8, false, 0xF003, st)) and ok;

    for ([_]usize{ 4, 8, 12, 16 }) |m_rows| {
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            ok = (try checkGroupedDecodeParity(m_rows, 64, 512, 512, 8, false, out_dt, 0xF500 + m_rows, st)) and ok;
            ok = (try checkGroupedDecodeParity(m_rows, 64, 2048, 512, 8, true, out_dt, 0xF600 + m_rows, st)) and ok;
        }
    }
    ok = (try checkGroupedDecodeParity(8, 32, 768, 512, 8, true, .bfloat16, 0xF699, st)) and ok;
    for ([_]usize{ 1, 4, 256 }) |m_rows| {
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |rt_dt| {
            ok = (try checkAddSharedGateParity(m_rows, 2048, rt_dt, .bfloat16, 0xF700 + m_rows, st)) and ok;
        }
    }

    // Decode parity at M = 1, 4, 8 (K=512/1024/2048, inter=512, topk=8, E=16)
    for ([_]usize{ 1, 4 }) |m_rows| {
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            ok = (try checkDecodeParity(m_rows, 16, 512, 512, 8, out_dt, 0xF100 + m_rows, st)) and ok;
            ok = (try checkDecodeParity(m_rows, 16, 2048, 512, 8, out_dt, 0xF200 + m_rows, st)) and ok;
        }
    }
    ok = (try checkDecodeParity(8, 16, 1024, 512, 8, .bfloat16, 0xF299, st)) and ok;
    ok = (try checkOddTailDecode(4, 16, 768, 768, 4, 0xF2AA, st)) and ok;

    // Prefill parity at M = 1, 4, 8, 17, 32, 64, 256, 1024 (BM=32, 64 & 128) + S=8192 rand & skew
    for ([_]usize{ 1, 4, 8, 17, 32, 64 }) |m_rows| {
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            ok = (try checkPrefillParityBm(m_rows, 8, 512, 512, 8, 64, out_dt, 0xF300 + m_rows, st)) and ok;
            ok = (try checkPrefillParityBm(m_rows, 16, 2048, 512, 4, 32, out_dt, 0xF380 + m_rows, st)) and ok;
            ok = (try checkPrefillParityBm(m_rows, 16, 2048, 512, 4, 64, out_dt, 0xF400 + m_rows, st)) and ok;
            ok = (try checkPrefillParityBm(m_rows, 16, 2048, 512, 4, 128, out_dt, 0xF480 + m_rows, st)) and ok;
        }
    }
    ok = (try checkPrefillParityBm(256, 16, 2048, 512, 8, 32, .bfloat16, 0xF48F, st)) and ok;
    ok = (try checkPrefillParityBm(256, 16, 2048, 512, 8, 64, .bfloat16, 0xF490, st)) and ok;
    ok = (try checkPrefillParityBm(256, 16, 2048, 512, 8, 128, .bfloat16, 0xF491, st)) and ok;
    ok = (try checkPrefillParityBm(1024, 16, 2048, 512, 8, 32, .bfloat16, 0xF493, st)) and ok;
    ok = (try checkPrefillParityBm(1024, 16, 2048, 512, 8, 64, .bfloat16, 0xF492, st)) and ok;
    ok = (try checkPrefillParity(32, 8, 512, 768, 4, .bfloat16, 0xF455, st)) and ok;
    ok = (try checkFastPrefillAndSharedFuseParity(st)) and ok;
    ok = (try checkResidentPrefillParity(st)) and ok;
    ok = (try checkS2NrepParity(st)) and ok;
    ok = (try checkS1SplitFastSiluPairAndS2Ot64Parity(st)) and ok;
    ok = (try checkS1SplitDirectParity(st)) and ok;
    ok = (try checkS1SplitMaxPairsAndPrewarm(st)) and ok;
    ok = (try checkPrefillLargeCosineAndBench(st)) and ok;

    std.debug.print("gpu-nax hint8_moe_fused: parity (decode M=1,4,8 + odd-256 tail + prefill M=1,4,8,17,32,64,256,1024,8192 rand/skew BM=32/64/128 + S1_FAST/S1_RESIDENT/S2_FAST/S2_FUSE_SHARED/S2_NREP) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}

fn checkS2NrepParity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;

    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_PIPE",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_DF_BM",
        "TNX_MOE_S1_DF_TILEX",
        "MLX_SERVE_QWEN4_MOE_ROUTER_I8",
        "MLX_SERVE_QWEN4_SHARED_S1_FUSED",
        "TNX_MOE_SWQ_FAST",
        "TNX_MOE_SWQ_RPS",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_ROWS", "16", 1);

    const NrepCase = struct { m_rows: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, seed: u64 };
    const cases = [_]NrepCase{
        .{ .m_rows = 64, .n_exp = 16, .k_dim = 2048, .inter = 512, .topk = 8, .seed = 0xE2064 },
        .{ .m_rows = 256, .n_exp = 32, .k_dim = 2048, .inter = 512, .topk = 8, .seed = 0xE2256 },
        .{ .m_rows = 8192, .n_exp = 256, .k_dim = 2048, .inter = 512, .topk = 8, .seed = 0xE8192 },
        // Fallback guard case: k_dim=256 is not divisible by BN*NREP = 128*4 = 512
        .{ .m_rows = 64, .n_exp = 8, .k_dim = 256, .inter = 512, .topk = 4, .seed = 0xE2257 },
    };

    var ok = true;
    for (cases) |cs| {
        const m_rows = cs.m_rows;
        const n_exp = cs.n_exp;
        const k_dim = cs.k_dim;
        const inter = cs.inter;
        const topk = cs.topk;
        const total_pairs = m_rows * topk;
        const ig = @divExact(inter, 256);

        var prng = std.Random.DefaultPrng.init(cs.seed);
        const rng = prng.random();

        const act_q_buf = try alloc.alloc(i8, total_pairs * inter);
        defer alloc.free(act_q_buf);
        const act_s_buf = try alloc.alloc(f32, ig * total_pairs);
        defer alloc.free(act_s_buf);
        const dn_q_buf = try alloc.alloc(i8, n_exp * k_dim * inter);
        defer alloc.free(dn_q_buf);
        const dn_s_buf = try alloc.alloc(f32, n_exp * k_dim * ig);
        defer alloc.free(dn_s_buf);

        const aq_u64 = std.mem.bytesAsSlice(u64, act_q_buf);
        for (aq_u64) |*v| v.* = rng.int(u64);
        const dn_u64 = std.mem.bytesAsSlice(u64, dn_q_buf);
        for (dn_u64) |*v| v.* = rng.int(u64);
        for (act_s_buf) |*s_p| s_p.* = 0.01 + 0.005 * rng.float(f32);
        for (dn_s_buf) |*s_p| s_p.* = 0.003 + 0.002 * rng.float(f32);

        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, cs.seed + 1);

        const act_q = mlx.mlx_array_new_data(act_q_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(inter) }, 2, .int8);
        defer _ = mlx.mlx_array_free(act_q);
        const act_s = mlx.mlx_array_new_data(act_s_buf.ptr, &[_]c_int{ @intCast(ig), @intCast(total_pairs) }, 2, .float32);
        defer _ = mlx.mlx_array_free(act_s);
        const w_dn = mlx.mlx_array_new_data(dn_q_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter) }, 3, .int8);
        defer _ = mlx.mlx_array_free(w_dn);
        const ws_dn = mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(ig) }, 3, .float32);
        defer _ = mlx.mlx_array_free(ws_dn);
        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const sc_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sc_f32);
        var sc_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc_bf);
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, st));

        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
        defer rt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ act_q, act_s, w_dn, ws_dn, sc_bf, rt.tiles, rt.count, rt.order });

        _ = setenv("TNX_MOE_S2_TILEX", "0", 1);
        _ = setenv("TNX_MOE_S2_NREP", "1", 1);
        const y_base = try coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
        defer _ = mlx.mlx_array_free(y_base);
        try mlx.check(mlx.mlx_array_eval(y_base));

        const ArmCfg = struct { tilex: [*:0]const u8, nrep: [*:0]const u8 };
        const arm_cfgs = [_]ArmCfg{
            .{ .tilex = "1", .nrep = "2" },
            .{ .tilex = "1", .nrep = "4" },
            .{ .tilex = "0", .nrep = "4" },
        };
        for (arm_cfgs) |ac| {
            _ = setenv("TNX_MOE_S2_TILEX", ac.tilex, 1);
            _ = setenv("TNX_MOE_S2_NREP", ac.nrep, 1);
            const y_got = try coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y_got);
            try mlx.check(mlx.mlx_array_eval(y_got));

            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var non_finite: usize = 0;
            for (0..m_rows * k_dim) |idx| {
                const gv = arrays.outAt(y_got, .bfloat16, idx);
                const rv = arrays.outAt(y_base, .bfloat16, idx);
                if (!std.math.isFinite(gv) or !std.math.isFinite(rv)) non_finite += 1;
                dot += gv * rv;
                na += gv * gv;
                nb += rv * rv;
            }
            const cos = dot / (@sqrt(na * nb) + 1e-30);
            if (non_finite != 0 or !std.math.isFinite(cos) or !(cos >= 0.9995)) {
                std.debug.print("TNX_MOE_S2_NREP M={d} K={d} TILEX={s} NREP={s} non_finite={d} cos={d:.6} -> FAIL\n", .{ m_rows, k_dim, ac.tilex, ac.nrep, non_finite, cos });
                ok = false;
            }
        }
    }
    return ok;
}

fn checkS1SplitFastSiluPairAndS2Ot64Parity(st: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;

    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
        "TNX_MOE_S1_SPLIT_BM128",
        "TNX_MOE_S1_COALESCE",
        "TNX_MOE_S1_P_PERSIST",
        "TNX_MOE_S1_P_BN",
        "TNX_MOE_S1_P_NSG",
        "TNX_MOE_S1_P_TBATCH",
        "TNX_MOE_S1_PAIR",
        "TNX_MOE_S1_P_TILEX",
        "TNX_MOE_S1_P_OVERLAP",
        "TNX_MOE_S1_FAST_SILU",
        "TNX_MOE_S1_SW_BF16",
        "TNX_MOE_S1_SW_F16",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_COALESCE",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    const m_rows: usize = 77;
    const n_exp: usize = 16;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    const total_pairs = m_rows * topk;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xD1901);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0xD1902, true);
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xD1903);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();

    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const sc_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(sc_f32);
    var sc_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc_bf);
    try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, st));

    var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();
    try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, weights.w_gu, weights.ws_gu, weights.w_dn, weights.ws_dn, sc_bf, rt.tiles, rt.count, rt.rmap, rt.order });

    // Baseline reference (S1_SPLIT=0, S2_OT_ROWS=16)
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
    _ = setenv("TNX_MOE_S1_FAST", "0", 1);
    _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
    _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
    _ = setenv("TNX_MOE_S1_SPLIT_BM128", "0", 1);
    _ = setenv("TNX_MOE_S1_COALESCE", "0", 1);
    _ = setenv("TNX_MOE_S1_P_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_P_BN", "64", 1);
    _ = setenv("TNX_MOE_S1_P_NSG", "4", 1);
    _ = setenv("TNX_MOE_S1_P_TBATCH", "1", 1);
    _ = setenv("TNX_MOE_S1_PAIR", "0", 1);
    _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
    _ = setenv("TNX_MOE_S1_FAST_SILU", "0", 1);
    _ = setenv("TNX_MOE_S1_SW_BF16", "0", 1);
    _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_COALESCE", "0", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", "0", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_ROWS", "16", 1);
    _ = unsetenv("TNX_MOE_S2_OT_F16");
    _ = setenv("TNX_MOE_S2_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
    _ = setenv("TNX_MOE_S2_NREP", "1", 1);

    var qa_base = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
    defer qa_base.deinit();
    const y_ref_f32 = try coopGemmStage2ScatterB256Bm(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
    defer _ = mlx.mlx_array_free(y_ref_f32);
    try evalSlice(&[_]mlx.mlx_array{ qa_base.q, qa_base.s, y_ref_f32 });

    const ref_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(ref_v);
    const got_v = try alloc.alloc(f64, m_rows * k_dim);
    defer alloc.free(got_v);
    for (0..m_rows * k_dim) |idx| ref_v[idx] = arrays.outAt(y_ref_f32, .float32, idx);

    var ok = true;

    // 1. S1_SPLIT (BM=64 BN=64 NSG=4) with FAST_SILU=1 and PAIR=0/1/2 (T_BATCH=1/2)
    const S1TestArm = struct { persist: [*:0]const u8, p_persist: [*:0]const u8, pair: [*:0]const u8, tbatch: [*:0]const u8, fast_silu: [*:0]const u8 };
    const s1_arms = [_]S1TestArm{
        .{ .persist = "0", .p_persist = "0", .pair = "0", .tbatch = "1", .fast_silu = "1" },
        .{ .persist = "0", .p_persist = "0", .pair = "1", .tbatch = "1", .fast_silu = "0" },
        .{ .persist = "0", .p_persist = "0", .pair = "1", .tbatch = "1", .fast_silu = "1" },
        .{ .persist = "0", .p_persist = "0", .pair = "2", .tbatch = "1", .fast_silu = "1" },
        .{ .persist = "1", .p_persist = "1", .pair = "0", .tbatch = "2", .fast_silu = "1" },
    };
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
    for (s1_arms) |arm| {
        _ = setenv("TNX_MOE_EXPERT_PERSIST", arm.persist, 1);
        _ = setenv("TNX_MOE_S1_P_PERSIST", arm.p_persist, 1);
        _ = setenv("TNX_MOE_S1_PAIR", arm.pair, 1);
        _ = setenv("TNX_MOE_S1_P_TBATCH", arm.tbatch, 1);
        _ = setenv("TNX_MOE_S1_FAST_SILU", arm.fast_silu, 1);
        var qa = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa.deinit();
        _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        const y_s1 = try coopGemmStage2ScatterB256Bm(qa.q, weights.w_dn, qa.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_s1);
        try mlx.check(mlx.mlx_array_eval(y_s1));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_s1, .float32, idx);
        const l2 = relL2Slice(got_v, ref_v);
        if (!std.math.isFinite(l2) or l2 >= 1e-2) {
            std.debug.print("S1_SPLIT(BN=64,NSG=4,P={s},PAIR={s},FS={s}) rel_l2={e:.3} -> FAIL\n", .{ arm.persist, arm.pair, arm.fast_silu, l2 });
            ok = false;
        }
    }
    _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
    _ = setenv("TNX_MOE_S1_FAST_SILU", "0", 1);
    _ = setenv("TNX_MOE_S1_PAIR", "0", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);

    // 2. S2_OT_ROWS=64 parity (BM=64, BN=128/64, NSG=8/4, TILEX=1, PAIR=1/0/2, OT_F16 auto/0/1)
    const S2OtArm = struct { bn: [*:0]const u8, nsg: [*:0]const u8, pair: [*:0]const u8, ot_f16: ?[*:0]const u8 };
    const s2_ot_arms = [_]S2OtArm{
        .{ .bn = "128", .nsg = "8", .pair = "1", .ot_f16 = null },
        .{ .bn = "128", .nsg = "8", .pair = "0", .ot_f16 = null },
        .{ .bn = "128", .nsg = "8", .pair = "2", .ot_f16 = null },
        .{ .bn = "64", .nsg = "4", .pair = "1", .ot_f16 = "0" },
        .{ .bn = "64", .nsg = "4", .pair = "2", .ot_f16 = "1" },
    };
    _ = setenv("TNX_MOE_S2_OT_ROWS", "64", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "1", 1);
    for (s2_ot_arms) |arm| {
        _ = setenv("TNX_MOE_S2_BN", arm.bn, 1);
        _ = setenv("TNX_MOE_S2_NSG", arm.nsg, 1);
        _ = setenv("TNX_MOE_S2_PAIR", arm.pair, 1);
        if (arm.ot_f16) |f16v| {
            _ = setenv("TNX_MOE_S2_OT_F16", f16v, 1);
        } else {
            _ = unsetenv("TNX_MOE_S2_OT_F16");
        }
        const y_ot = try coopGemmStage2ScatterB256Bm(qa_base.q, weights.w_dn, qa_base.s, weights.ws_dn, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .float32, 64, st);
        defer _ = mlx.mlx_array_free(y_ot);
        try mlx.check(mlx.mlx_array_eval(y_ot));
        for (0..m_rows * k_dim) |idx| got_v[idx] = arrays.outAt(y_ot, .float32, idx);
        const l2 = relL2Slice(got_v, ref_v);
        if (!std.math.isFinite(l2) or l2 >= 1e-2) {
            std.debug.print("S2_OT_ROWS=64(BN={s},NSG={s},PAIR={s}) rel_l2={e:.3} -> FAIL\n", .{ arm.bn, arm.nsg, arm.pair, l2 });
            ok = false;
        }
    }

    return ok;
}

test "gpu-nax: hint8_moe_fused S1_FAST_SILU, S1_PAIR_NSG4, and S2_OT64 parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkS1SplitFastSiluPairAndS2Ot64Parity(mlx.gpuStream()))) return error.ParityTestFailed;
}

fn checkS1SplitDirectParity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const root = @import("../root.zig");
    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
        "TNX_MOE_S1_SPLIT_BM128",
        "TNX_MOE_S1_COALESCE",
        "TNX_MOE_S1_P_PERSIST",
        "TNX_MOE_S1_P_BN",
        "TNX_MOE_S1_P_NSG",
        "TNX_MOE_S1_P_TBATCH",
        "TNX_MOE_S1_PAIR",
        "TNX_MOE_S1_P_TILEX",
        "TNX_MOE_S1_P_OVERLAP",
        "TNX_MOE_S1_FAST_SILU",
        "TNX_MOE_S1_SW_BF16",
        "TNX_MOE_S1_SW_F16",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_PIPE",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_DF_BM",
        "TNX_MOE_S1_DF_TILEX",
        "MLX_SERVE_QWEN4_MOE_ROUTER_I8",
        "MLX_SERVE_QWEN4_SHARED_S1_FUSED",
        "TNX_MOE_SWQ_FAST",
        "TNX_MOE_SWQ_RPS",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    const DirectArm = struct { bn: [*:0]const u8, nsg: [*:0]const u8, tilex: [*:0]const u8, sw_bf16: [*:0]const u8 };
    const arms = [_]DirectArm{
        .{ .bn = "64", .nsg = "4", .tilex = "1", .sw_bf16 = "0" },
        .{ .bn = "64", .nsg = "4", .tilex = "0", .sw_bf16 = "1" },
        .{ .bn = "128", .nsg = "8", .tilex = "1", .sw_bf16 = "0" },
        .{ .bn = "128", .nsg = "8", .tilex = "0", .sw_bf16 = "1" },
    };

    const n_exp: usize = 16;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    const ig = @divExact(inter, 256);

    var ok = true;
    for ([_]usize{ 17, 64, 256 }) |m_rows| {
        const total_pairs = m_rows * topk;
        var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xD3600 + m_rows);
        defer weights.deinit();

        const x_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, 0xD3610 + m_rows, true);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xD3620 + m_rows);

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
        var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
        defer xq.deinit();

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
        defer rt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, weights.w_gu, weights.ws_gu, rt.tiles, rt.count, rt.rmap });

        // Reference MODE 25 (S1_SPLIT=1, SPLIT_DIRECT=0)
        _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
        _ = setenv("TNX_MOE_S1_FAST", "0", 1);
        _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
        _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
        _ = setenv("TNX_MOE_S1_SPLIT_BM128", "0", 1);
        _ = setenv("TNX_MOE_S1_COALESCE", "0", 1);
        _ = setenv("TNX_MOE_S1_P_PERSIST", "0", 1);
        _ = setenv("TNX_MOE_S1_P_BN", "64", 1);
        _ = setenv("TNX_MOE_S1_P_NSG", "4", 1);
        _ = setenv("TNX_MOE_S1_P_TBATCH", "1", 1);
        _ = setenv("TNX_MOE_S1_PAIR", "0", 1);
        _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
        _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
        _ = setenv("TNX_MOE_S1_FAST_SILU", "0", 1);
        _ = setenv("TNX_MOE_S1_SW_BF16", "0", 1);
        _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "0", 1);
        _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "0", 1);

        var qa_ref = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_ref.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s });
        const ref_q = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
        defer alloc.free(ref_q);
        const ref_s = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

        const ref_v = try alloc.alloc(f64, total_pairs * inter);
        defer alloc.free(ref_v);
        const pipe0_v = try alloc.alloc(f64, total_pairs * inter);
        defer alloc.free(pipe0_v);
        const got_v = try alloc.alloc(f64, total_pairs * inter);
        defer alloc.free(got_v);
        for (0..total_pairs) |r| {
            for (0..inter) |c| {
                const g = c / 256;
                ref_v[r * inter + c] = @as(f64, @floatFromInt(ref_q[r * inter + c])) * @as(f64, ref_s[g * total_pairs + r]);
            }
        }

        _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
        const pipes = [_][*:0]const u8{ "0", "1", "2" };
        for (arms) |arm| {
            _ = setenv("TNX_MOE_S1_P_BN", arm.bn, 1);
            _ = setenv("TNX_MOE_S1_P_NSG", arm.nsg, 1);
            _ = setenv("TNX_MOE_S1_P_TILEX", arm.tilex, 1);
            _ = setenv("TNX_MOE_S1_SW_BF16", arm.sw_bf16, 1);

            for (pipes) |pipe_str| {
                _ = setenv("TNX_MOE_S1_DIRECT_PIPE", pipe_str, 1);

                var qa = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
                defer qa.deinit();
                try evalSlice(&[_]mlx.mlx_array{ qa.q, qa.s });
                const got_q = try readInt8AsI32(qa.q, total_pairs * inter, st);
                defer alloc.free(got_q);
                const got_s = (mlx.mlx_array_data_float32(qa.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

                for (0..total_pairs) |r| {
                    for (0..inter) |c| {
                        const g = c / 256;
                        const val = @as(f64, @floatFromInt(got_q[r * inter + c])) * @as(f64, got_s[g * total_pairs + r]);
                        if (!std.math.isFinite(val)) {
                            std.debug.print("S1_SPLIT_DIRECT M={d} BN={s} NSG={s} TILEX={s} BF16={s} PIPE={s} non-finite at ({d},{d})\n", .{ m_rows, arm.bn, arm.nsg, arm.tilex, arm.sw_bf16, pipe_str, r, c });
                            return false;
                        }
                        got_v[r * inter + c] = val;
                    }
                }
                if (pipe_str[0] == '0') {
                    @memcpy(pipe0_v, got_v);
                    const l2 = relL2Slice(got_v, ref_v);
                    const tol: f64 = if (arm.sw_bf16[0] == '1') 1e-2 else 1e-4;
                    if (!std.math.isFinite(l2) or l2 >= tol) {
                        std.debug.print("S1_SPLIT_DIRECT M={d} BN={s} NSG={s} TILEX={s} BF16={s} PIPE=0 rel_l2={e:.3} -> FAIL\n", .{ m_rows, arm.bn, arm.nsg, arm.tilex, arm.sw_bf16, l2 });
                        ok = false;
                    }
                } else {
                    const l2 = relL2Slice(got_v, pipe0_v);
                    const tol: f64 = if (arm.sw_bf16[0] == '1') 1e-2 else 1e-4;
                    if (!std.math.isFinite(l2) or l2 >= tol) {
                        std.debug.print("S1_SPLIT_DIRECT M={d} BN={s} NSG={s} TILEX={s} BF16={s} PIPE={s} vs PIPE=0 rel_l2={e:.3} -> FAIL\n", .{ m_rows, arm.bn, arm.nsg, arm.tilex, arm.sw_bf16, pipe_str, l2 });
                        ok = false;
                    }
                }
            }
        }
    }
    return ok;
}

test "gpu-nax: hint8_moe_fused S1_SPLIT_DIRECT parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkS1SplitDirectParity(mlx.gpuStream()))) return error.ParityTestFailed;
}

fn checkS1DirectFusedParity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const root = @import("../root.zig");
    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
        "TNX_MOE_S1_SPLIT_BM128",
        "TNX_MOE_S1_COALESCE",
        "TNX_MOE_S1_P_PERSIST",
        "TNX_MOE_S1_P_BN",
        "TNX_MOE_S1_P_NSG",
        "TNX_MOE_S1_P_TBATCH",
        "TNX_MOE_S1_PAIR",
        "TNX_MOE_S1_P_TILEX",
        "TNX_MOE_S1_P_OVERLAP",
        "TNX_MOE_S1_FAST_SILU",
        "TNX_MOE_S1_SW_BF16",
        "TNX_MOE_S1_SW_F16",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_PIPE",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_DF_BM",
        "TNX_MOE_S1_DF_TILEX",
        "MLX_SERVE_QWEN4_MOE_ROUTER_I8",
        "MLX_SERVE_QWEN4_SHARED_S1_FUSED",
        "TNX_MOE_SWQ_FAST",
        "TNX_MOE_SWQ_RPS",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    const DfArm = struct { mode: [*:0]const u8, bm: [*:0]const u8, tilex: [*:0]const u8 };
    const arms = [_]DfArm{
        .{ .mode = "1", .bm = "32", .tilex = "1" },
        .{ .mode = "1", .bm = "32", .tilex = "0" },
        .{ .mode = "1", .bm = "64", .tilex = "1" },
        .{ .mode = "1", .bm = "64", .tilex = "0" },
        .{ .mode = "2", .bm = "32", .tilex = "1" },
    };

    const n_exp: usize = 16;
    const k_dim: usize = 2048;
    const inter: usize = 512;
    const topk: usize = 8;
    const ig = @divExact(inter, 256);

    var ok = true;
    for ([_]usize{ 17, 64, 256 }) |m_rows| {
        const total_pairs = m_rows * topk;
        var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xD3700 + m_rows);
        defer weights.deinit();

        const x_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, 0xD3710 + m_rows, true);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xD3720 + m_rows);

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
        var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
        defer xq.deinit();

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
        defer rt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, weights.w_gu, weights.ws_gu, rt.tiles, rt.count, rt.rmap });

        // Reference MODE 25 + MODE 26
        _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
        _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
        _ = setenv("TNX_MOE_S1_FAST", "0", 1);
        _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
        _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
        _ = setenv("TNX_MOE_S1_SPLIT_BM128", "0", 1);
        _ = setenv("TNX_MOE_S1_COALESCE", "0", 1);
        _ = setenv("TNX_MOE_S1_P_PERSIST", "0", 1);
        _ = setenv("TNX_MOE_S1_P_BN", "64", 1);
        _ = setenv("TNX_MOE_S1_P_NSG", "4", 1);
        _ = setenv("TNX_MOE_S1_P_TBATCH", "1", 1);
        _ = setenv("TNX_MOE_S1_PAIR", "0", 1);
        _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
        _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
        _ = setenv("TNX_MOE_S1_FAST_SILU", "0", 1);
        _ = setenv("TNX_MOE_S1_SW_BF16", "0", 1);
        _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
        _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "0", 1);
        _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "0", 1);
        _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);

        var qa_ref = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_ref.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s });
        const ref_q = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
        defer alloc.free(ref_q);
        const ref_s = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

        const ref_v = try alloc.alloc(f64, total_pairs * inter);
        defer alloc.free(ref_v);
        const got_v = try alloc.alloc(f64, total_pairs * inter);
        defer alloc.free(got_v);
        const ref_s_f64 = try alloc.alloc(f64, ig * total_pairs);
        defer alloc.free(ref_s_f64);
        const got_s_f64 = try alloc.alloc(f64, ig * total_pairs);
        defer alloc.free(got_s_f64);
        for (0..ig * total_pairs) |si| ref_s_f64[si] = @as(f64, ref_s[si]);
        for (0..total_pairs) |r| {
            for (0..inter) |c| {
                const g = c / 256;
                ref_v[r * inter + c] = @as(f64, @floatFromInt(ref_q[r * inter + c])) * @as(f64, ref_s[g * total_pairs + r]);
            }
        }

        for (arms) |arm| {
            _ = setenv("TNX_MOE_S1_DIRECT_FUSED", arm.mode, 1);
            _ = setenv("TNX_MOE_S1_DF_BM", arm.bm, 1);
            _ = setenv("TNX_MOE_S1_DF_TILEX", arm.tilex, 1);

            var qa = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            defer qa.deinit();
            try evalSlice(&[_]mlx.mlx_array{ qa.q, qa.s });
            const got_q = try readInt8AsI32(qa.q, total_pairs * inter, st);
            defer alloc.free(got_q);
            const got_s = (mlx.mlx_array_data_float32(qa.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

            for (0..ig * total_pairs) |si| {
                if (!std.math.isFinite(got_s[si])) {
                    std.debug.print("S1_DIRECT_FUSED M={d} BM={s} TILEX={s} non-finite ACT_S at {d}\n", .{ m_rows, arm.bm, arm.tilex, si });
                    return false;
                }
                got_s_f64[si] = @as(f64, got_s[si]);
            }
            var q_diff_max: i32 = 0;
            for (0..total_pairs) |r| {
                for (0..inter) |c| {
                    const g = c / 256;
                    const idx = r * inter + c;
                    const dq = @as(i32, @intCast(@abs(got_q[idx] - ref_q[idx])));
                    if (dq > q_diff_max) q_diff_max = dq;
                    const val = @as(f64, @floatFromInt(got_q[idx])) * @as(f64, got_s[g * total_pairs + r]);
                    if (!std.math.isFinite(val)) {
                        std.debug.print("S1_DIRECT_FUSED M={d} BM={s} TILEX={s} non-finite at ({d},{d})\n", .{ m_rows, arm.bm, arm.tilex, r, c });
                        return false;
                    }
                    got_v[idx] = val;
                }
            }
            const l2_v = relL2Slice(got_v, ref_v);
            const l2_s = relL2Slice(got_s_f64, ref_s_f64);
            if (!std.math.isFinite(l2_v) or l2_v >= 1e-3 or !std.math.isFinite(l2_s) or l2_s >= 1e-3 or q_diff_max > 2) {
                std.debug.print("S1_DIRECT_FUSED M={d} BM={s} TILEX={s} rel_l2_v={e:.3} rel_l2_s={e:.3} q_diff_max={d} -> FAIL\n", .{ m_rows, arm.bm, arm.tilex, l2_v, l2_s, q_diff_max });
                ok = false;
            }
        }
    }
    return ok;
}

test "gpu-nax: hint8_moe_fused S1_DIRECT_FUSED parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkS1DirectFusedParity(mlx.gpuStream()))) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused S2_NREP parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkS2NrepParity(mlx.gpuStream()))) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused S1_FAST, S2_FAST, and S2_FUSE_SHARED parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkFastPrefillAndSharedFuseParity(mlx.gpuStream()))) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused S1_RESIDENT parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkResidentPrefillParity(mlx.gpuStream()))) return error.ParityTestFailed;
}

fn checkS1SplitMaxPairsGate() !void {
    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_PERSIST",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);

    // Default / 0 = unlimited (preserves existing behavior across all sizes)
    _ = unsetenv("TNX_MOE_S1_SPLIT_MAX_PAIRS");
    try std.testing.expect(resolveS1Split(64, 10720, false));
    try std.testing.expect(resolveS1Split(64, 65536, false));
    _ = setenv("TNX_MOE_S1_SPLIT_MAX_PAIRS", "0", 1);
    try std.testing.expect(resolveS1Split(64, 65536, false));

    // Upper-bound gate: small M (S=1340 -> 10720 pairs) uses split, large M (S=8192 -> 65536 pairs) falls back to MODE 20
    _ = setenv("TNX_MOE_S1_SPLIT_MAX_PAIRS", "16384", 1);
    try std.testing.expect(resolveS1Split(64, 10720, false));
    try std.testing.expect(resolveS1Split(64, 16384, false));
    try std.testing.expect(!resolveS1Split(64, 16385, false));
    try std.testing.expect(!resolveS1Split(64, 65536, false));
    try std.testing.expect(!resolveS1Split(32, 10720, false));

    _ = setenv("TNX_MOE_S1_SPLIT", "0", 1);
    try std.testing.expect(!resolveS1Split(64, 10720, false));
}

fn checkS1SplitMaxPairsAndPrewarm(st: mlx.mlx_stream) !bool {
    try checkS1SplitMaxPairsGate();

    const env_names = [_][*:0]const u8{
        "TNX_MOE_BM",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_MAX_PAIRS",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BM_MIN_PAIRS",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_PIPE",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_DF_BM",
        "TNX_MOE_S1_DF_TILEX",
        "MLX_SERVE_QWEN4_MOE_ROUTER_I8",
        "MLX_SERVE_QWEN4_SHARED_S1_FUSED",
        "TNX_MOE_SWQ_FAST",
        "TNX_MOE_SWQ_RPS",
        "TNX_MOE_RQ_FAST",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_PAIR",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_BM", "64", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
    _ = setenv("TNX_MOE_S1_FAST", "0", 1);
    _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_MAX_PAIRS", "16384", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BM_MIN_PAIRS", "32768", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_ROWS", "16", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "0", 1);
    _ = setenv("TNX_MOE_S2_NREP", "1", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "0", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_MOE_ROUTER_I8", "0", 1);
    _ = setenv("MLX_SERVE_QWEN4_SHARED_S1_FUSED", "1", 1);
    _ = setenv("TNX_MOE_SWQ_FAST", "0", 1);
    _ = unsetenv("TNX_MOE_SWQ_RPS");
    _ = setenv("TNX_MOE_RQ_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_DET_I32", "0", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "1", 1);

    try prewarmPrefillPsos(st);

    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        const has_route = (route_hist_kernel != null) and (route_scan_kernel != null) and (route_scatter_kernel != null);
        const has_s1 = (stage1_pre_kernel != null) and (stage1_split_sw_kernel != null) and (rot_quant256_kernel != null);
        const has_s2_kern = stage2_scatter_kernel != null;
        var has_bm64 = false;
        var has_bm32 = false;
        var it = g_stage2_scatter_h8_cfgs.keyIterator();
        while (it.next()) |kp| {
            if (kp.bm_in == 64 and kp.bm_t == 64) has_bm64 = true;
            if (kp.bm_in == 64 and kp.bm_t == 32) has_bm32 = true;
        }
        if (!has_route or !has_s1 or !has_s2_kern or !has_bm64 or !has_bm32) {
            std.debug.print("prewarmPrefillPsos FAIL: route={} s1={} s2_kern={} bm64={} bm32={}\n", .{ has_route, has_s1, has_s2_kern, has_bm64, has_bm32 });
            return false;
        }
    }

    _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "2", 1);
    try prewarmPrefillPsos(st);

    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        const has_direct = stage1_split_sw_direct_kernel != null;
        var has_pipe2 = false;
        var it_d = g_stage1_split_sw_direct_cfgs.keyIterator();
        while (it_d.next()) |kp| {
            if (kp.pipe_t == 2) has_pipe2 = true;
        }
        if (!has_direct or !has_pipe2) {
            std.debug.print("prewarmPrefillPsos direct FAIL: has_direct={} has_pipe2={}\n", .{ has_direct, has_pipe2 });
            return false;
        }
    }

    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "1", 1);
    _ = setenv("TNX_MOE_S1_DF_BM", "32", 1);
    _ = setenv("TNX_MOE_S1_DF_TILEX", "1", 1);
    _ = setenv("MLX_SERVE_QWEN4_MOE_ROUTER_I8", "1", 1);
    _ = setenv("MLX_SERVE_QWEN4_SHARED_S1_FUSED", "0", 1);
    _ = setenv("TNX_MOE_SWQ_FAST", "1", 1);
    _ = unsetenv("TNX_MOE_SWQ_RPS");
    try prewarmPrefillPsos(st);
    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        const has_df = stage1_direct_fused_kernel != null;
        var has_df_bm32 = false;
        var it_df = g_stage1_direct_fused_cfgs.keyIterator();
        while (it_df.next()) |kp| {
            if (kp.bm_t == 32 and kp.nsg_t == 8 and kp.tile_x) has_df_bm32 = true;
        }
        const has_router_i8 = router_topk_gate_prefill_i8_kernel != null;
        var has_swq_fast = false;
        var it_swq = g_swq_h8_cfgs.keyIterator();
        while (it_swq.next()) |kp| {
            if (kp.swq_fast and kp.swq_rps == 4 and kp.inter == 512) has_swq_fast = true;
        }
        if (!has_df or !has_df_bm32 or !has_router_i8 or !has_swq_fast) {
            std.debug.print("prewarmPrefillPsos direct_fused/i8/swq FAIL: has_df={} has_df_bm32={} has_router_i8={} has_swq_fast={}\n", .{ has_df, has_df_bm32, has_router_i8, has_swq_fast });
            return false;
        }
    }

    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "2", 1);
    _ = setenv("TNX_MOE_S2_DET_I32", "2", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "2", 1);
    try prewarmPrefillPsos(st);
    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        const has_df_pipe = stage1_direct_fused_pipe_kernel != null;
        var has_df_pipe_cfg = false;
        var it_df2 = g_stage1_direct_fused_cfgs.keyIterator();
        while (it_df2.next()) |kp| {
            if (kp.pipe_mode and kp.bm_t == 32 and kp.nsg_t == 8 and kp.tile_x) has_df_pipe_cfg = true;
        }
        const has_det2_sh = det_i32_fin_dual_shared_kernel != null;
        // TNX_MOE_S2_PAIR=2 is set above, so the prewarm builds the Stage-2 config the call will take: tile pair 2.
        var has_det2_pair2 = false;
        var it_d2 = g_stage2_det_i32_cfgs.keyIterator();
        while (it_d2.next()) |kp| {
            if (kp.det_mode == 2 and kp.base.bm_t == 64 and kp.base.tile_pair == 2) has_det2_pair2 = true;
        }
        if (!has_df_pipe or !has_df_pipe_cfg or !has_det2_sh or !has_det2_pair2) {
            std.debug.print("prewarmPrefillPsos pipe/det2 FAIL: df_pipe={} cfg={} det2_sh={} pair2={}\n", .{ has_df_pipe, has_df_pipe_cfg, has_det2_sh, has_det2_pair2 });
            return false;
        }
    }
    return true;
}

test "hint8_moe_fused: TNX_MOE_S1_SPLIT_MAX_PAIRS shape gate" {
    try checkS1SplitMaxPairsGate();
}

test "gpu-nax: hint8_moe_fused S1_SPLIT_MAX_PAIRS and prewarmPrefillPsos" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkS1SplitMaxPairsAndPrewarm(mlx.gpuStream()))) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused dense S1 FAST and router prefill fused parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const st = mlx.gpuStream();
    if (!(try checkDenseStage1FastParity(st))) return error.ParityTestFailed;
    for ([_]usize{ 17, 32, 64, 77, 256 }) |m_rows| {
        if (!(try checkRouterTopKGatePrefillParity(m_rows, 2048, 256, 8, .bfloat16, "16", "8", "0", 0xFE50 + m_rows, st))) return error.ParityTestFailed;
        if (!(try checkRouterTopKGatePrefillParity(m_rows, 2048, 256, 8, .bfloat16, "32", "8", "0", 0xFE60 + m_rows, st))) return error.ParityTestFailed;
    }
    if (!(try checkRouterTopKGatePrefillParity(77, 2048, 256, 8, .bfloat16, "16", "8", "1", 0xFE71, st))) return error.ParityTestFailed;
    if (!(try checkRouterTopKGatePrefillParity(64, 1024, 200, 8, .bfloat16, "16", "8", "0", 0xFE72, st))) return error.ParityTestFailed;
}

fn checkRouterTopKGatePrefillI8Case(
    m_rows: usize,
    k_dim: usize,
    e_cnt: usize,
    topk: usize,
    out_dt: mlx.mlx_dtype,
    bm_str: [*:0]const u8,
    seed: u64,
    st: mlx.mlx_stream,
) !bool {
    const sv_bm = try SavedEnv.save("TNX_MOE_ROUTER_I8_BM");
    defer sv_bm.restore();
    const sv_nsg = try SavedEnv.save("TNX_MOE_ROUTER_I8_NSG");
    defer sv_nsg.restore();
    _ = setenv("TNX_MOE_ROUTER_I8_BM", bm_str, 1);
    _ = setenv("TNX_MOE_ROUTER_I8_NSG", "8", 1);

    const alloc = std.heap.c_allocator;
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 1, true);
    const wr_buf = try alloc.alloc(f32, k_dim * e_cnt);
    defer alloc.free(wr_buf);
    fillNormalBuf(wr_buf, seed + 2, true);
    const wsg_buf = try alloc.alloc(f32, k_dim);
    defer alloc.free(wsg_buf);
    fillNormalBuf(wsg_buf, seed + 3, true);

    const x_f = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f);
    const wr_f = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(e_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wr_f);
    const wsg_f = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ @intCast(k_dim), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsg_f);

    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f, .bfloat16, st));
    var wr_ke_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_ke_bf);
    try mlx.check(mlx.mlx_astype(&wr_ke_bf, wr_f, .bfloat16, st));
    var wsg_k1_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_k1_bf);
    try mlx.check(mlx.mlx_astype(&wsg_k1_bf, wsg_f, .bfloat16, st));

    var wr_ek_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_ek_tr);
    try mlx.check(mlx.mlx_transpose(&wr_ek_tr, wr_ke_bf, st));
    var wr_ek_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_ek_bf);
    try mlx.check(mlx.mlx_contiguous(&wr_ek_bf, wr_ek_tr, false, st));

    var wsg_1k_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_1k_tr);
    try mlx.check(mlx.mlx_transpose(&wsg_1k_tr, wsg_k1_bf, st));
    var wsg_1k_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_1k_bf);
    try mlx.check(mlx.mlx_contiguous(&wsg_1k_bf, wsg_1k_tr, false, st));

    const root = @import("../root.zig");
    const fmt_k: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };
    var qx = try root.quantizeI8(x_bf, fmt_k, .x, st);
    defer qx.deinit();
    var qwr = try root.quantizeI8(wr_ek_bf, fmt_k, .w, st);
    defer qwr.deinit();
    const wsg_rot_2d = try root.rotateHint8(wsg_1k_bf, 256, .float32, st);
    defer _ = mlx.mlx_array_free(wsg_rot_2d);
    var wsg_rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_rot);
    try mlx.check(mlx.mlx_reshape(&wsg_rot, wsg_rot_2d, &[_]c_int{@intCast(k_dim)}, 1, st));

    var fus = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), out_dt, st);
    defer fus.deinit();

    var rl_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rl_ref);
    try mlx.check(mlx.mlx_matmul(&rl_ref, x_bf, wr_ke_bf, st));
    const rt_ref = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
        st,
        rl_ref,
        .{ .ctx = null },
        @intCast(topk),
        .softmax,
        true,
        1.0,
        out_dt,
        0,
        0,
        null,
    )) orelse return error.FusedRouterDeclined;
    defer _ = mlx.mlx_array_free(rt_ref.inds);
    defer _ = mlx.mlx_array_free(rt_ref.norm_scores);
    defer if (rt_ref.gate_logit.ctx != null) {
        _ = mlx.mlx_array_free(rt_ref.gate_logit);
    };
    var sg_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_ref);
    try mlx.check(mlx.mlx_matmul(&sg_ref, x_bf, wsg_k1_bf, st));

    var inds_g_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_g_i32);
    try mlx.check(mlx.mlx_astype(&inds_g_i32, fus.inds_u32, .int32, st));
    var inds_r_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_r_i32);
    try mlx.check(mlx.mlx_astype(&inds_r_i32, rt_ref.inds, .int32, st));

    try evalSlice(&[_]mlx.mlx_array{ inds_g_i32, inds_r_i32, fus.scores, rt_ref.norm_scores, fus.sg_logit, sg_ref });

    const ig_ptr = mlx.mlx_array_data_int32(inds_g_i32).?;
    const ir_ptr = mlx.mlx_array_data_int32(inds_r_i32).?;

    var overlap_hits: usize = 0;
    var top1_hits: usize = 0;
    for (0..m_rows) |r_idx| {
        const base_off = r_idx * topk;
        if (ig_ptr[base_off] == ir_ptr[base_off]) top1_hits += 1;
        for (0..topk) |j_idx| {
            const g_id = ig_ptr[base_off + j_idx];
            for (0..topk) |k_idx| {
                if (g_id == ir_ptr[base_off + k_idx]) {
                    overlap_hits += 1;
                    break;
                }
            }
        }
    }
    const overlap = @as(f64, @floatFromInt(overlap_hits)) / @as(f64, @floatFromInt(m_rows * topk));
    const top1 = @as(f64, @floatFromInt(top1_hits)) / @as(f64, @floatFromInt(m_rows));

    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..m_rows * topk) |idx| {
        const g = arrays.outAt(fus.scores, out_dt, idx);
        if (!std.math.isFinite(g)) {
            std.debug.print("RouterPrefillI8 M={d} non-finite score at {d}\n", .{ m_rows, idx });
            return false;
        }
        const r = arrays.outAt(rt_ref.norm_scores, out_dt, idx);
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const cos_sc = dot / (@sqrt(na * nb) + 1e-30);

    var sdot: f64 = 0.0;
    var sna: f64 = 0.0;
    var snb: f64 = 0.0;
    for (0..m_rows) |idx| {
        const g = arrays.outAt(fus.sg_logit, out_dt, idx);
        if (!std.math.isFinite(g)) {
            std.debug.print("RouterPrefillI8 M={d} non-finite sg_logit at {d}\n", .{ m_rows, idx });
            return false;
        }
        const r = arrays.outAt(sg_ref, .bfloat16, idx);
        sdot += g * r;
        sna += g * g;
        snb += r * r;
    }
    const cos_sg = sdot / (@sqrt(sna * snb) + 1e-30);

    std.debug.print(
        "  RouterPrefillI8 M={d} E={d} K={d} BM={s}: overlap{d}={d:.4} top1={d:.4} cos_sc={d:.6} cos_sg={d:.6}\n",
        .{ m_rows, e_cnt, k_dim, bm_str, topk, overlap, top1, cos_sc, cos_sg },
    );
    if (!(cos_sg >= 0.999 and overlap >= 0.95)) {
        std.debug.print("  RouterPrefillI8 M={d} E={d} K={d} BM={s} -> FAIL\n", .{ m_rows, e_cnt, k_dim, bm_str });
        return false;
    }
    return true;
}

fn checkRouterTopKGatePrefillI8BmConsistency(
    m_rows: usize,
    k_dim: usize,
    e_cnt: usize,
    topk: usize,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    st: mlx.mlx_stream,
) !bool {
    const sv_bm = try SavedEnv.save("TNX_MOE_ROUTER_I8_BM");
    defer sv_bm.restore();
    const sv_nsg = try SavedEnv.save("TNX_MOE_ROUTER_I8_NSG");
    defer sv_nsg.restore();
    _ = setenv("TNX_MOE_ROUTER_I8_NSG", "8", 1);

    const alloc = std.heap.c_allocator;
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, seed + 1, true);
    const wr_buf = try alloc.alloc(f32, e_cnt * k_dim);
    defer alloc.free(wr_buf);
    fillNormalBuf(wr_buf, seed + 2, true);
    const wsg_buf = try alloc.alloc(f32, k_dim);
    defer alloc.free(wsg_buf);
    fillNormalBuf(wsg_buf, seed + 3, true);

    const x_f = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f);
    const wr_f = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(e_cnt), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wr_f);
    const wsg_f = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ 1, @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsg_f);

    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f, .bfloat16, st));
    var wr_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_bf);
    try mlx.check(mlx.mlx_astype(&wr_bf, wr_f, .bfloat16, st));
    var wsg_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_bf);
    try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f, .bfloat16, st));

    const root = @import("../root.zig");
    const fmt_k: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };
    var qx = try root.quantizeI8(x_bf, fmt_k, .x, st);
    defer qx.deinit();
    var qwr = try root.quantizeI8(wr_bf, fmt_k, .w, st);
    defer qwr.deinit();
    const wsg_rot_2d = try root.rotateHint8(wsg_bf, 256, .float32, st);
    defer _ = mlx.mlx_array_free(wsg_rot_2d);
    var wsg_rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_rot);
    try mlx.check(mlx.mlx_reshape(&wsg_rot, wsg_rot_2d, &[_]c_int{@intCast(k_dim)}, 1, st));

    _ = setenv("TNX_MOE_ROUTER_I8_BM", "16", 1);
    var out16 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), out_dt, st);
    defer out16.deinit();
    _ = setenv("TNX_MOE_ROUTER_I8_BM", "32", 1);
    var out32 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), out_dt, st);
    defer out32.deinit();
    _ = setenv("TNX_MOE_ROUTER_I8_BM", "64", 1);
    var out64 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), out_dt, st);
    defer out64.deinit();

    var ind16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ind16);
    try mlx.check(mlx.mlx_astype(&ind16, out16.inds_u32, .int32, st));
    var i32_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(i32_a);
    try mlx.check(mlx.mlx_astype(&i32_a, out32.inds_u32, .int32, st));
    var i64_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(i64_a);
    try mlx.check(mlx.mlx_astype(&i64_a, out64.inds_u32, .int32, st));

    try evalSlice(&[_]mlx.mlx_array{
        ind16,          i32_a,          i64_a,
        out16.scores,   out32.scores,   out64.scores,
        out16.sg_logit, out32.sg_logit, out64.sg_logit,
    });

    const p16 = mlx.mlx_array_data_int32(ind16).?;
    const p32 = mlx.mlx_array_data_int32(i32_a).?;
    const p64 = mlx.mlx_array_data_int32(i64_a).?;
    for (0..m_rows * topk) |idx| {
        if (p16[idx] != p32[idx] or p16[idx] != p64[idx]) {
            std.debug.print("RouterPrefillI8 BM consistency inds mismatch at {d}: bm16={d} bm32={d} bm64={d}\n", .{ idx, p16[idx], p32[idx], p64[idx] });
            return false;
        }
        const s16 = arrays.outAt(out16.scores, out_dt, idx);
        const s32 = arrays.outAt(out32.scores, out_dt, idx);
        const s64 = arrays.outAt(out64.scores, out_dt, idx);
        if (!std.math.isFinite(s16) or !std.math.isFinite(s32) or !std.math.isFinite(s64)) return false;
        if (@abs(s16 - s32) > 1e-4 or @abs(s16 - s64) > 1e-4) {
            std.debug.print("RouterPrefillI8 BM consistency score diff at {d}: {d} vs {d} vs {d}\n", .{ idx, s16, s32, s64 });
            return false;
        }
    }
    for (0..m_rows) |idx| {
        const g16 = arrays.outAt(out16.sg_logit, out_dt, idx);
        const g32 = arrays.outAt(out32.sg_logit, out_dt, idx);
        const g64 = arrays.outAt(out64.sg_logit, out_dt, idx);
        if (!std.math.isFinite(g16) or !std.math.isFinite(g32) or !std.math.isFinite(g64)) return false;
        if (@abs(g16 - g32) > 5e-2 or @abs(g16 - g64) > 5e-2) {
            std.debug.print("RouterPrefillI8 BM consistency sg diff at {d}: {d} vs {d} vs {d}\n", .{ idx, g16, g32, g64 });
            return false;
        }
    }
    return true;
}

fn benchRouterTopKGatePrefillI8(st: mlx.mlx_stream) !void {
    const m_rows: usize = 8192;
    const k_dim: usize = 2048;
    const e_cnt: usize = 256;
    const topk: usize = 8;

    const sv_pf_bm = try SavedEnv.save("TNX_MOE_ROUTER_PF_BM");
    defer sv_pf_bm.restore();
    const sv_pf_nsg = try SavedEnv.save("TNX_MOE_ROUTER_PF_NSG");
    defer sv_pf_nsg.restore();
    const sv_pf_dyn = try SavedEnv.save("TNX_MOE_ROUTER_PF_DYN");
    defer sv_pf_dyn.restore();
    const sv_i8_bm = try SavedEnv.save("TNX_MOE_ROUTER_I8_BM");
    defer sv_i8_bm.restore();
    const sv_i8_nsg = try SavedEnv.save("TNX_MOE_ROUTER_I8_NSG");
    defer sv_i8_nsg.restore();

    const alloc = std.heap.c_allocator;
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x75A1, true);
    const wr_buf = try alloc.alloc(f32, k_dim * e_cnt);
    defer alloc.free(wr_buf);
    fillNormalBuf(wr_buf, 0x75A2, true);
    const wsg_buf = try alloc.alloc(f32, k_dim);
    defer alloc.free(wsg_buf);
    fillNormalBuf(wsg_buf, 0x75A3, true);

    const x_f = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f);
    const wr_f = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(e_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wr_f);
    const wsg_f = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ @intCast(k_dim), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsg_f);

    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f, .bfloat16, st));
    var wr_ke_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_ke_bf);
    try mlx.check(mlx.mlx_astype(&wr_ke_bf, wr_f, .bfloat16, st));
    var wsg_k1_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_k1_bf);
    try mlx.check(mlx.mlx_astype(&wsg_k1_bf, wsg_f, .bfloat16, st));

    var wr_ek_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_ek_tr);
    try mlx.check(mlx.mlx_transpose(&wr_ek_tr, wr_ke_bf, st));
    var wr_ek_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_ek_bf);
    try mlx.check(mlx.mlx_contiguous(&wr_ek_bf, wr_ek_tr, false, st));
    var wsg_1k_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_1k_tr);
    try mlx.check(mlx.mlx_transpose(&wsg_1k_tr, wsg_k1_bf, st));
    var wsg_1k_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_1k_bf);
    try mlx.check(mlx.mlx_contiguous(&wsg_1k_bf, wsg_1k_tr, false, st));

    const root = @import("../root.zig");
    const fmt_k: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };
    var qx = try root.quantizeI8(x_bf, fmt_k, .x, st);
    defer qx.deinit();
    var qwr = try root.quantizeI8(wr_ek_bf, fmt_k, .w, st);
    defer qwr.deinit();
    const wsg_rot_2d = try root.rotateHint8(wsg_1k_bf, 256, .float32, st);
    defer _ = mlx.mlx_array_free(wsg_rot_2d);
    var wsg_rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_rot);
    try mlx.check(mlx.mlx_reshape(&wsg_rot, wsg_rot_2d, &[_]c_int{@intCast(k_dim)}, 1, st));

    try evalSlice(&[_]mlx.mlx_array{ x_bf, wr_ke_bf, wsg_k1_bf, qx.q, qx.s, qwr.q, qwr.s, wsg_rot });

    const rtr_iters: usize = 6;
    const rtr_flops_40l: f64 = 40.0 * 2.0 * 8192.0 * 257.0 * 2048.0 / 1.0e12;

    // 1. Unfused MLX ref
    for (0..2) |_| {
        var rlu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rlu);
        try mlx.check(mlx.mlx_matmul(&rlu, x_bf, wr_ke_bf, st));
        const rtu = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
            st,
            rlu,
            .{ .ctx = null },
            @intCast(topk),
            .softmax,
            true,
            1.0,
            .bfloat16,
            0,
            0,
            .{ .x = x_bf, .w = wsg_k1_bf },
        )) orelse return error.FusedRouterDeclined;
        try evalSlice(&[_]mlx.mlx_array{ rtu.inds, rtu.norm_scores, rtu.gate_logit });
        _ = mlx.mlx_array_free(rtu.inds);
        _ = mlx.mlx_array_free(rtu.norm_scores);
        _ = mlx.mlx_array_free(rtu.gate_logit);
    }
    var rtu_ev: [18]mlx.mlx_array = @splat(.{ .ctx = null });
    const ts_ru = nowNs();
    for (0..rtr_iters) |i| {
        var rlu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rlu);
        try mlx.check(mlx.mlx_matmul(&rlu, x_bf, wr_ke_bf, st));
        const rtu = (try sdk.blocks.moe.router_kernel.moeRouterTopK(
            st,
            rlu,
            .{ .ctx = null },
            @intCast(topk),
            .softmax,
            true,
            1.0,
            .bfloat16,
            0,
            0,
            .{ .x = x_bf, .w = wsg_k1_bf },
        )) orelse return error.FusedRouterDeclined;
        rtu_ev[i * 3 + 0] = rtu.inds;
        rtu_ev[i * 3 + 1] = rtu.norm_scores;
        rtu_ev[i * 3 + 2] = rtu.gate_logit;
    }
    try evalSlice(&rtu_ev);
    const ms_ru = @as(f64, @floatFromInt(nowNs() - ts_ru)) / (@as(f64, @floatFromInt(rtr_iters)) * 1_000_000.0);
    for (rtu_ev) |arr_u| _ = mlx.mlx_array_free(arr_u);
    std.debug.print(
        "  [BENCH] RouterPrefill Unfused MLX (M=8192): 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
        .{ ms_ru, ms_ru * 40.0, rtr_flops_40l / (ms_ru * 40.0 / 1000.0) },
    );

    // 2. BF16 Fused MODE 34
    _ = setenv("TNX_MOE_ROUTER_PF_NSG", "8", 1);
    _ = setenv("TNX_MOE_ROUTER_PF_DYN", "0", 1);
    for ([_][*:0]const u8{ "16", "32" }) |bm_bf| {
        _ = setenv("TNX_MOE_ROUTER_PF_BM", bm_bf, 1);
        for (0..2) |_| {
            var rw = try moeRouterTopKGatePrefill(x_bf, wr_ke_bf, wsg_k1_bf, @intCast(topk), .bfloat16, st);
            try evalSlice(&[_]mlx.mlx_array{ rw.inds_u32, rw.scores, rw.sg_logit });
            rw.deinit();
        }
        var rt_tmp: [6]RouterTopKGateOut = undefined;
        var rt_ev: [18]mlx.mlx_array = @splat(.{ .ctx = null });
        const ts_bf = nowNs();
        for (0..rtr_iters) |i| {
            rt_tmp[i] = try moeRouterTopKGatePrefill(x_bf, wr_ke_bf, wsg_k1_bf, @intCast(topk), .bfloat16, st);
            rt_ev[i * 3 + 0] = rt_tmp[i].inds_u32;
            rt_ev[i * 3 + 1] = rt_tmp[i].scores;
            rt_ev[i * 3 + 2] = rt_tmp[i].sg_logit;
        }
        try evalSlice(&rt_ev);
        const ms_bf = @as(f64, @floatFromInt(nowNs() - ts_bf)) / (@as(f64, @floatFromInt(rtr_iters)) * 1_000_000.0);
        for (0..rtr_iters) |i| rt_tmp[i].deinit();
        std.debug.print(
            "  [BENCH] RouterPrefill BF16 MODE34 (BM={s}, M=8192): 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
            .{ bm_bf, ms_bf, ms_bf * 40.0, rtr_flops_40l / (ms_bf * 40.0 / 1000.0) },
        );
    }

    // 3. HINT8 INT8 NAX MODE 35
    _ = setenv("TNX_MOE_ROUTER_I8_NSG", "8", 1);
    for ([_][*:0]const u8{ "16", "32", "64" }) |bm_i8| {
        _ = setenv("TNX_MOE_ROUTER_I8_BM", bm_i8, 1);
        for (0..2) |_| {
            var rw = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
            try evalSlice(&[_]mlx.mlx_array{ rw.inds_u32, rw.scores, rw.sg_logit });
            rw.deinit();
        }
        var rt_tmp: [6]RouterTopKGateOut = undefined;
        var rt_ev: [18]mlx.mlx_array = @splat(.{ .ctx = null });
        const ts_i8 = nowNs();
        for (0..rtr_iters) |i| {
            rt_tmp[i] = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
            rt_ev[i * 3 + 0] = rt_tmp[i].inds_u32;
            rt_ev[i * 3 + 1] = rt_tmp[i].scores;
            rt_ev[i * 3 + 2] = rt_tmp[i].sg_logit;
        }
        try evalSlice(&rt_ev);
        const ms_i8 = @as(f64, @floatFromInt(nowNs() - ts_i8)) / (@as(f64, @floatFromInt(rtr_iters)) * 1_000_000.0);
        for (0..rtr_iters) |i| rt_tmp[i].deinit();
        std.debug.print(
            "  [BENCH] RouterPrefillI8 INT8 MODE35 (BM={s}, M=8192): 1L={d:.3}ms 40L={d:.2}ms ({d:.1} TF/s)\n",
            .{ bm_i8, ms_i8, ms_i8 * 40.0, rtr_flops_40l / (ms_i8 * 40.0 / 1000.0) },
        );
    }
}

fn checkRouterTopKGatePrefillI8All(st: mlx.mlx_stream) !bool {
    var ok = true;
    for ([_]usize{ 17, 64, 1340, 8192 }) |m_rows| {
        ok = (try checkRouterTopKGatePrefillI8Case(m_rows, 2048, 256, 8, .bfloat16, "32", 0x75B0 + m_rows, st)) and ok;
    }
    ok = (try checkRouterTopKGatePrefillI8BmConsistency(77, 2048, 256, 8, .bfloat16, 0x75C1, st)) and ok;
    ok = (try checkRouterTopKGatePrefillI8Case(64, 1024, 200, 8, .float32, "32", 0x75C2, st)) and ok;
    return ok;
}

test "gpu-nax: hint8_moe_fused router prefill i8 parity and bench" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const st = mlx.gpuStream();
    if (!(try checkRouterTopKGatePrefillI8All(st))) return error.ParityTestFailed;
    try benchRouterTopKGatePrefillI8(st);
}

fn checkDet5ParityAndDeterminism(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const env_names = [_][*:0]const u8{
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_S2_TILEX",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_ROWS", "16", 1);
    _ = setenv("TNX_MOE_S2_OT_F16", "0", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "0", 1);

    const m_rows: usize = 33;
    const n_exp: usize = 8;
    const k_dim: usize = 512;
    const inter: usize = 512;
    const topk: usize = 8;
    const total_pairs = m_rows * topk;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xDE7501);
    defer weights.deinit();

    // Scale down weights by 200x so Stage-2 produces values >= 32.0f, exercising DET5 overflow log + MODE 46 + bloom.
    const scale_ovf = mlx.mlx_array_new_float(200.0);
    defer _ = mlx.mlx_array_free(scale_ovf);
    var ws_dn_ovf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_dn_ovf);
    try mlx.check(mlx.mlx_multiply(&ws_dn_ovf, weights.ws_dn, scale_ovf, st));

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0xDE7502, true);
    const sh_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(sh_buf);
    fillNormalBuf(sh_buf, 0xDE7503, true);
    const gate_buf = try alloc.alloc(f32, m_rows);
    defer alloc.free(gate_buf);
    fillNormalBuf(gate_buf, 0xDE7504, true);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xDE7505);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

    const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(sh_f32);
    var sh_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sh_bf16);
    try mlx.check(mlx.mlx_astype(&sh_bf16, sh_f32, .bfloat16, st));

    const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{@intCast(m_rows)}, 1, .float32);
    defer _ = mlx.mlx_array_free(gate_f32);
    var gate_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_bf16);
    try mlx.check(mlx.mlx_astype(&gate_bf16, gate_f32, .bfloat16, st));

    const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_f32);
    var scores_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_bf16);
    try mlx.check(mlx.mlx_astype(&scores_bf16, scores_f32, .bfloat16, st));

    const root = @import("../root.zig");
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();

    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();

    var qa = try coopGemmStage1SwigluQuantB256Bm(
        xq.q,
        weights.w_gu,
        xq.s,
        weights.ws_gu,
        rt.tiles,
        rt.count,
        rt.rmap,
        @intCast(total_pairs),
        rt.max_tiles,
        @intCast(inter),
        @intCast(k_dim),
        true,
        64,
        st,
    );
    defer qa.deinit();
    try evalSlice(&[_]mlx.mlx_array{ qa.q, qa.s, ws_dn_ovf, sh_bf16, gate_bf16, scores_bf16, rt.tiles, rt.count, rt.order });

    var ok = true;
    for ([_][*:0]const u8{ "0", "1" }) |s2_fast_str| {
        _ = setenv("TNX_MOE_S2_FAST", s2_fast_str, 1);
        for ([_]bool{ false, true }) |use_ovf| {
            const ws_use = if (use_ovf) ws_dn_ovf else weights.ws_dn;
            for ([_]bool{ false, true }) |with_sh| {
                _ = setenv("TNX_MOE_S2_DET_I32", "2", 1);
                const y_ref = if (with_sh)
                    try coopGemmStage2ScatterB256BmWithShared(qa.q, weights.w_dn, qa.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st)
                else
                    try coopGemmStage2ScatterB256Bm(qa.q, weights.w_dn, qa.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
                defer _ = mlx.mlx_array_free(y_ref);

                _ = setenv("TNX_MOE_S2_DET_I32", "5", 1);
                const y_d5a = if (with_sh)
                    try coopGemmStage2ScatterB256BmWithShared(qa.q, weights.w_dn, qa.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st)
                else
                    try coopGemmStage2ScatterB256Bm(qa.q, weights.w_dn, qa.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
                defer _ = mlx.mlx_array_free(y_d5a);

                const y_d5b = if (with_sh)
                    try coopGemmStage2ScatterB256BmWithShared(qa.q, weights.w_dn, qa.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st)
                else
                    try coopGemmStage2ScatterB256Bm(qa.q, weights.w_dn, qa.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
                defer _ = mlx.mlx_array_free(y_d5b);

                try evalSlice(&[_]mlx.mlx_array{ y_ref, y_d5a, y_d5b });
                var mismatches: usize = 0;
                var non_rep: usize = 0;
                for (0..m_rows * k_dim) |idx| {
                    const b_ref = host.bf16Bits(arrays.outAt(y_ref, .bfloat16, idx));
                    const b_a = host.bf16Bits(arrays.outAt(y_d5a, .bfloat16, idx));
                    const b_b = host.bf16Bits(arrays.outAt(y_d5b, .bfloat16, idx));
                    if (b_ref != b_a) mismatches += 1;
                    if (b_a != b_b) non_rep += 1;
                }
                if (mismatches != 0 or non_rep != 0) {
                    std.debug.print("DET_I32=5 fast={s} ovf={} shared={}: mismatches={d} non_rep={d} -> FAIL\n", .{ s2_fast_str, use_ovf, with_sh, mismatches, non_rep });
                    ok = false;
                }
            }
        }
    }

    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_DET_I32", "5", 1);
    try prewarmPrefillPsos(st);
    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        if (stage2_det_i32_det5_kernel == null or det5_build_table_kernel == null or det_i32_fin_det5_kernel == null or det_i32_fin_det5_shared_kernel == null) {
            std.debug.print("DET_I32=5 prewarm FAIL\n", .{});
            ok = false;
        }
    }
    return ok;
}

fn checkRqFastParity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const env_names = [_][*:0]const u8{
        "TNX_MOE_RQ_FAST",
        "TNX_MOE_S1_SW_BF16",
        "TNX_MOE_S1_SW_F16",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_EXPERT_PERSIST",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);

    const m_rows: usize = 77;
    const n_exp: usize = 8;
    const k_dim: usize = 512;
    const inter: usize = 512;
    const topk: usize = 8;
    const total_pairs = m_rows * topk;
    const ig = @divExact(inter, 256);

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0x26FA57);
    defer weights.deinit();
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x26FA58, true);
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0x26FA59);

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
    const root = @import("../root.zig");
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();
    try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, weights.w_gu, weights.ws_gu, rt.tiles, rt.count, rt.rmap });

    const SwArm = struct { name: [*:0]const u8, bf16: [*:0]const u8, f16: [*:0]const u8 };
    const sw_arms = [_]SwArm{
        .{ .name = "bf16", .bf16 = "1", .f16 = "0" },
        .{ .name = "f16", .bf16 = "0", .f16 = "1" },
        .{ .name = "f32", .bf16 = "0", .f16 = "0" },
    };
    var ok = true;
    for (sw_arms) |sw_arm| {
        _ = setenv("TNX_MOE_S1_SW_BF16", sw_arm.bf16, 1);
        _ = setenv("TNX_MOE_S1_SW_F16", sw_arm.f16, 1);

        _ = setenv("TNX_MOE_RQ_FAST", "0", 1);
        var qa_ref = try coopGemmStage1SwigluQuantB256BmOpts(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, .{ .split_override = true, .pre_override = true }, st);
        defer qa_ref.deinit();

        _ = setenv("TNX_MOE_RQ_FAST", "1", 1);
        var qa_fast = try coopGemmStage1SwigluQuantB256BmOpts(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, .{ .split_override = true, .pre_override = true }, st);
        defer qa_fast.deinit();

        try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s, qa_fast.q, qa_fast.s });
        const q_ref = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
        defer alloc.free(q_ref);
        const q_fast = try readInt8AsI32(qa_fast.q, total_pairs * inter, st);
        defer alloc.free(q_fast);
        const s_ref = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData)[0 .. ig * total_pairs];
        const s_fast = (mlx.mlx_array_data_float32(qa_fast.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

        var q_diff: usize = 0;
        var s_diff: usize = 0;
        for (0..total_pairs * inter) |qi| {
            if (q_ref[qi] != q_fast[qi]) q_diff += 1;
        }
        for (0..ig * total_pairs) |si| {
            if (@as(u32, @bitCast(s_ref[si])) != @as(u32, @bitCast(s_fast[si]))) s_diff += 1;
        }
        if (q_diff != 0 or s_diff != 0) {
            std.debug.print("TNX_MOE_RQ_FAST=1 dt={s}: q_diff={d} s_diff={d} -> FAIL\n", .{ sw_arm.name, q_diff, s_diff });
            ok = false;
        }
    }

    _ = setenv("TNX_MOE_S1_SW_BF16", "1", 1);
    _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
    _ = setenv("TNX_MOE_RQ_FAST", "1", 1);
    try prewarmPrefillPsos(st);
    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        if (rot_quant256_fast_kernel == null) {
            std.debug.print("TNX_MOE_RQ_FAST=1 prewarm FAIL\n", .{});
            ok = false;
        }
    }
    return ok;
}

test "gpu-nax: hint8_moe_fused DET_I32=5 parity and determinism" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkDet5ParityAndDeterminism(mlx.gpuStream()))) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused RQ_FAST=1 bit-for-bit parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkRqFastParity(mlx.gpuStream()))) return error.ParityTestFailed;
}
