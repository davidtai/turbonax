//! Fused HINT8 3D MoE kernels (`I8-H256-B256F`):
//!   - `coopGemmStage1SwigluQuantB256`: prefill BM=64 x block_inter=256 NAX Stage-1 + SwiGLU + H256 + F quant
//!   - `swigluQuantHint8`: standalone fused SwiGLU + splitmix64 + FWHT + F quantizer for any `inter`
//!   - `coopGemmStage2ScatterB256`: prefill BM=64 x BN=128 NAX Stage-2 + weighted atomic scatter-reduce -> `[M, K]`
//!   - `moeGemvStage1SwigluRot`: decode M=1..8 Stage-1 + SwiGLU + splitmix64 + H256 FWHT -> `act_rot [M*topk, inter]`
//!   - `moeGemvStage2WeightedSum`: decode M=1..8 Stage-2 across `topk` experts + weighted sum -> `[M, K]`

const std = @import("std");
const dispatch_env = @import("../dispatch_env.zig");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const hint8_gemv = @import("hint8_gemv.zig");
const hint8_moe = @import("hint8_moe.zig");
const SIGN_LUT_HEADER = @import("sign_lut.zig").SIGN_LUT_HEADER;
const H4L_LUT_HEADER = @embedFile("../hint4l/lut.metal");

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
const GroupSmallMCfgKey = struct { total_pairs: c_int, e_cnt: c_int, max_u: c_int, emit_inv: bool = false };
const GroupedH8CfgKey = struct { total_pairs: c_int, n_out: c_int, k_dim: c_int, topk: c_int, is_stage1: bool, apply_score: bool, max_u: c_int, x_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const AddSharedCfgKey = struct { m_rows: c_int, k_dim: c_int, rt_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int };
const SwigluQuantCfgKey = struct { total_pairs: c_int, inter: c_int, h: c_int, b_blk: c_int, invb_bits: u32, in_dt: mlx.mlx_dtype, swq_4row: bool, swq_fast: bool, swq_rps: c_int };
const SwigluQuantSkCfgKey = struct { m_rows: c_int, inter: c_int, sk: c_int, nsg: c_int, in_dt: mlx.mlx_dtype, round_bf16: bool = false };
const GemvI8H8CfgKey = struct { total_pairs: c_int, n_out: c_int, k_dim: c_int, topk: c_int, is_stage1: bool, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2I8H8CfgKey = struct { m_rows: c_int, k_dim: c_int, inter: c_int, topk: c_int, with_shared: bool, ind_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RotRouterGateCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, rot_dt: mlx.mlx_dtype };
const RotRouterTopKGateCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, rot_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1SharedMCfgKey = struct { m_rows: c_int, k_dim: c_int, n_out: c_int, topk: c_int, nsg: c_int, rows_sg: c_int, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RouterTopKGateCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, nsg: c_int, in_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1CoopH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, is_mapped: bool, e_half: c_int };
const Stage2ScatterH8CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype, bm_t: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, ot_f16: bool, tile_x: bool, expert_persist: bool, coalesce_tiles: bool, tile_pair: c_int, grid_exp: c_int, direct_scatter: bool, n_rep: c_int, compact_smem: bool = false, kg2_overlap: bool = false };
const Stage2SlotScatterCfgKey = struct { base: Stage2ScatterH8CfgKey, n_off: c_int, n_strip: c_int, slot_dt: mlx.mlx_dtype };
const SlotReduceCfgKey = struct { m_rows: c_int, k_strip: c_int, k_full: c_int, n_off: c_int, topk: c_int, slot_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int, tg_x: c_int, tg_y: c_int, with_shared: bool };
const DetI32FinCfgKey = struct { m_rows: c_int, k_out: c_int, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, vec_w: c_int, tg_x: c_int, tg_y: c_int, det_mode: u8, with_shared: bool };
const Stage2DetI32CfgKey = struct { base: Stage2ScatterH8CfgKey, det_mode: u8, inplace_acc: u8 = 0, e_range: bool = false, tile_grid_override: c_int = 0 };
const Stage2FastH8CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, ord_dt: mlx.mlx_dtype, bm_t: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, tile_x: bool, sc_smem: bool, det_i32_mode: u8 };
const GatherXCfgKey = struct { total_pairs: c_int, k_dim: c_int, m_rows: c_int };
const Stage1PreH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_sub: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, sgb: c_int, tile_x: bool, expert_persist: bool, tile_pair: c_int, grid_exp: c_int, half_reg: bool, e_half: c_int };
const Stage1FastH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_sub: c_int, bm_in: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, sgb: c_int, tile_x: bool, half_reg: bool, e_half: c_int };
const Stage1ResH8CfgKey = struct { total_pairs: c_int, max_chunks: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, ot_rows_t: c_int, sgb: c_int, batch_t: c_int, tile_x: bool, half_reg: bool, e_half: c_int };
const ResChunksCfgKey = struct { out_max_chunks: c_int, res_tiles: c_int };
const PairTilesCfgKey = struct { out_max_tiles: c_int };
const Stage1SplitSwigluCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, t_batch: c_int, tile_x: bool, expert_persist: bool, coalesce_tiles: bool, p_overlap: bool, fast_silu: bool, grid_exp: c_int, out_dt: mlx.mlx_dtype, e_half: c_int };
const Stage1SplitSwigluDirectCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, tile_x: bool, fast_silu: bool, pipe_t: c_int, m36_opa: bool = false, m36_overlap: c_int = 0, out_dt: mlx.mlx_dtype, e_half: c_int, e_range: bool = false, inplace_sw: bool = false };
const Stage1DirectFusedCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, nsg_t: c_int, tile_x: bool, fast_silu: bool, pipe_mode: bool, e_half: c_int };
const Stage1Hint4lInlineCfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k_dim: c_int, is_mapped: bool, fast_silu: bool, tile_pair: c_int };
const RotQuant256CfgKey = struct { total_pairs: c_int, inter: c_int, in_dt: mlx.mlx_dtype, rq_fast: u8, with_dep: bool = false };
const AllocStubCfgKey = struct { d0: c_int, d1: c_int, dt0: mlx.mlx_dtype, dt1: mlx.mlx_dtype, kind: u8 };
const Stage2SortedH8CfgKey = struct { total_pairs: c_int, max_tiles: c_int, k_dim: c_int, inter: c_int, out_dt: mlx.mlx_dtype, bm_t: c_int, bn_t: c_int, nsg_t: c_int, tile_x: bool };
const InvOrdCfgKey = struct { total_pairs: c_int, ord_dt: mlx.mlx_dtype };
const ScatterRedH8CfgKey = struct { m_rows: c_int, k_dim: c_int, topk: c_int, sc_dt: mlx.mlx_dtype, sh_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype, tg_t: c_int, vec_w: c_int, with_shared: bool };
const DenseStage1SwigluCfgKey = struct { m_rows: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, sgb_t: c_int };
const DenseStage1FastCfgKey = struct { m_rows: c_int, inter: c_int, k_dim: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, sgb_t: c_int, dual_t: c_int, swz_t: c_int, ot_rows_t: c_int };
const RouterTopKGatePrefillCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, bm_t: c_int, nsg_t: c_int, dyn_t: c_int, in_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const RouterTopKGatePrefillI8CfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, bm_t: c_int, nsg_t: c_int, out_dt: mlx.mlx_dtype };
const RouterTopKGateSmallM1tgCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, out_dt: mlx.mlx_dtype };
const RouterTopKGateSplitNGemmCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, bm_t: c_int, bn_t: c_int, nsg_t: c_int, sk_t: c_int };
const RouterTopKGateSplitNSoftmaxCfgKey = struct { m_rows: c_int, k_dim: c_int, e_cnt: c_int, topk: c_int, sk_t: c_int, out_dt: mlx.mlx_dtype };
var g_swiglu_rot_cfgs: std.AutoHashMapUnmanaged(SwigluRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_only_cfgs: std.AutoHashMapUnmanaged(SwigluRotCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_h8_shared_cfgs: std.AutoHashMapUnmanaged(Stage1H8SharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_h8_v24_cfgs: std.AutoHashMapUnmanaged(Stage1H8V24CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage1_dedup_h8_cfgs: std.AutoHashMapUnmanaged(Stage1DedupH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h8_cfgs: std.AutoHashMapUnmanaged(Stage2H8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_dedup_h8_cfgs: std.AutoHashMapUnmanaged(Stage2DedupH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h8_inline_shared_cfgs: std.AutoHashMapUnmanaged(Stage2H8InlineSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_group_sm_cfgs: std.AutoHashMapUnmanaged(GroupSmallMCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h8_cfgs: std.AutoHashMapUnmanaged(GroupedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_v2_h8_cfgs: std.AutoHashMapUnmanaged(GroupedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_add_shared_cfgs: std.AutoHashMapUnmanaged(AddSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_swq_h8_cfgs: std.AutoHashMapUnmanaged(SwigluQuantCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_swq_sk_h8_cfgs: std.AutoHashMapUnmanaged(SwigluQuantSkCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_i8_h8_cfgs: std.AutoHashMapUnmanaged(GemvI8H8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_i8_h8_cfgs: std.AutoHashMapUnmanaged(Stage2I8H8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_router_gate_cfgs: std.AutoHashMapUnmanaged(RotRouterGateCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_router_gate_shared_m_cfgs: std.AutoHashMapUnmanaged(RotRouterGateCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_router_topk_gate_cfgs: std.AutoHashMapUnmanaged(RotRouterTopKGateCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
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
var g_stage1_hint4l_inline_cfgs: std.AutoHashMapUnmanaged(Stage1Hint4lInlineCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_rot_quant256_cfgs: std.AutoHashMapUnmanaged(RotQuant256CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_sorted_h8_cfgs: std.AutoHashMapUnmanaged(Stage2SortedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_inv_ord_cfgs: std.AutoHashMapUnmanaged(InvOrdCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_scatter_red_h8_cfgs: std.AutoHashMapUnmanaged(ScatterRedH8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dense_stage1_cfgs: std.AutoHashMapUnmanaged(DenseStage1SwigluCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dense_stage1_fast_cfgs: std.AutoHashMapUnmanaged(DenseStage1FastCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_prefill_cfgs: std.AutoHashMapUnmanaged(RouterTopKGatePrefillCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_prefill_i8_cfgs: std.AutoHashMapUnmanaged(RouterTopKGatePrefillI8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_smallm_1tg_cfgs: std.AutoHashMapUnmanaged(RouterTopKGateSmallM1tgCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_splitn_gemm_cfgs: std.AutoHashMapUnmanaged(RouterTopKGateSplitNGemmCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_router_topk_gate_splitn_softmax_cfgs: std.AutoHashMapUnmanaged(RouterTopKGateSplitNSoftmaxCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_alloc_stub_cfgs: std.AutoHashMapUnmanaged(AllocStubCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var stage1_coop_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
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
var stage2_det_i32_det5_inplace_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_det_i32_det5_striped_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var det5_build_table_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_build_table_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var det5_build_table_dep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_build_table_dep_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var alloc_act_sw_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_init_zero_kernel: ?mlx.mlx_fast_metal_kernel = null;
var det5_alloc_ovf_kernel: ?mlx.mlx_fast_metal_kernel = null;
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
var stage1_pre_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_fast_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_res_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var res_chunks_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_split_sw_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_split_sw_direct_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_split_sw_direct_striped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_direct_fused_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_direct_fused_pipe_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_hint4l_inline_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_quant256_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_quant256_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_quant256_fast2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_quant256_dep_kernel: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };
var stage2_sorted_kernel: ?mlx.mlx_fast_metal_kernel = null;
var inv_ord_kernel: ?mlx.mlx_fast_metal_kernel = null;
var scatter_red_kernel: ?mlx.mlx_fast_metal_kernel = null;
var scatter_red_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_sk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_quant_sk_wrow_kernel: ?mlx.mlx_fast_metal_kernel = null;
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
var swiglu_rot_dep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_only_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_tiles_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var route_hist_kernel: ?mlx.mlx_fast_metal_kernel = null;
var route_scan_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var route_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;
var group_small_m_kernel: [4]?mlx.mlx_fast_metal_kernel = .{ null, null, null, null };
var grouped_gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_inv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_inv_dep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_inv_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_inv_dep_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_gemv_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_inv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_inv_dep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_inv_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_topk_shared_inv_dep_v4_kernel: ?mlx.mlx_fast_metal_kernel = null;
var add_shared_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_gemv_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_gemv_i8_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_router_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_router_gate_shared_m_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rot_router_topk_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_shared_m_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_prefill_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_prefill_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_smallm_1tg_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_splitn_gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_gate_splitn_softmax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_moe_group_desc_flag: std.atomic.Value(u8) = std.atomic.Value(u8).init(255); // 255=unset, 0=off(default), 1=on

/// Whether `moeGroupSmallM` sorts active experts descending by token count (`TNX_MOE_GROUP_DESC=1`, default OFF).
pub fn moeGroupDescEnabled() bool {
    const cached = g_moe_group_desc_flag.load(.acquire);
    if (cached != 255) return cached != 0;
    var parsed: u8 = 0;
    if (std.c.getenv("TNX_MOE_GROUP_DESC")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) parsed = 1;
    }
    g_moe_group_desc_flag.store(parsed, .release);
    return parsed != 0;
}

/// Test helper: clear cached `TNX_MOE_GROUP_DESC` flag so parity tests can toggle it in one process.
pub fn resetMoeGroupDescEnvForTest() void {
    g_moe_group_desc_flag.store(255, .release);
}

var g_sum_topk_v4_flag: std.atomic.Value(u8) = std.atomic.Value(u8).init(255); // 255=unset, 0=off(default), 1=on

/// Whether `moeSumTopK*` (`MODE 13`) and `moeSumTopKWithShared*` (`MODE 43`) use the vectorized `uint4` (8-elem) +
/// `simd_broadcast` preloaded `rows[8]` fast path (`TNX_SUM_TOPK_V4=1`, default OFF).
pub fn sumTopKV4Enabled() bool {
    const cached = g_sum_topk_v4_flag.load(.acquire);
    if (cached != 255) return cached != 0;
    var parsed: u8 = 0;
    if (std.c.getenv("TNX_SUM_TOPK_V4")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true")) parsed = 1;
    }
    g_sum_topk_v4_flag.store(parsed, .release);
    return parsed != 0;
}

/// Test helper: clear cached `TNX_SUM_TOPK_V4` flag so parity tests can toggle it in one process.
pub fn resetSumTopKV4EnvForTest() void {
    g_sum_topk_v4_flag.store(255, .release);
}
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
    const compact = @import("../mode_source.zig").forKernel(FUSED_SRC, hdr, "FUSED_MOE_MODE", "53");
    defer if (compact) |buf| std.heap.c_allocator.free(buf);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, in_vec, out_vec, if (compact) |buf| buf.ptr else FUSED_SRC, hdr, true, atomic_out);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getStage1CoopKernel(split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_coop_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 1\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 1\n" ++ MPP_HEADER;
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" };
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_swiglu_quant_b256_splitw" else "hint8_moe_coop_stage1_swiglu_quant_b256",
        ins,
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_coop_kernel[idx] = kern;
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
    return dispatch_env.flag("TNX_MOE_S2_DET5_ROWCHECK", false);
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

fn getStage2DetI32Det5InplaceKernel() !mlx.mlx_fast_metal_kernel {
    const rc_idx: usize = @intFromBool(det5RowcheckEnabled());
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_det_i32_det5_inplace_kernel[rc_idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (rc_idx != 0)
        "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#define INPLACE_ACC 1\n#define DET5_ROWCHECK 1\n#include <metal_atomic>\n" ++ MPP_HEADER
    else
        "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#define INPLACE_ACC 1\n#include <metal_atomic>\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        if (rc_idx != 0) "hint8_moe_coop_stage2_det_i32_det5_inplace_rc_b256" else "hint8_moe_coop_stage2_det_i32_det5_inplace_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES", "Y_IN", "OVF_CNT_IN" },
        &.{ "OVF_IDX", "OVF_VAL" },
        hdr,
        true,
    );
    stage2_det_i32_det5_inplace_kernel[rc_idx] = kern;
    return kern;
}

fn getStage2DetI32Det5StripedKernel() !mlx.mlx_fast_metal_kernel {
    const rc_idx: usize = @intFromBool(det5RowcheckEnabled());
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage2_det_i32_det5_striped_kernel[rc_idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (rc_idx != 0)
        "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#define INPLACE_ACC 2\n#define E_RANGE_T 1\n#define DET5_ROWCHECK 1\n#include <metal_atomic>\n" ++ MPP_HEADER
    else
        "#define FUSED_MOE_MODE 2\n#define DET_I32_MODE 5\n#define INPLACE_ACC 2\n#define E_RANGE_T 1\n#include <metal_atomic>\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        if (rc_idx != 0) "hint8_moe_coop_stage2_det_i32_det5_striped_rc_b256" else "hint8_moe_coop_stage2_det_i32_det5_striped_b256",
        &.{ "ACT_Q", "W_DN", "ACT_S", "WS_DN", "TILES", "TCOUNT", "ORDER", "SCORES", "EXPERT_TILE_OFF", "E_RANGE", "Y_IN", "OVF_IDX_IN", "OVF_VAL_IN", "OVF_CNT_IN", "DEP" },
        &.{"SYNC_OUT"},
        hdr,
        true,
    );
    stage2_det_i32_det5_striped_kernel[rc_idx] = kern;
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

fn getDet5BuildTableDepKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det5_build_table_dep_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 46\n#include <metal_atomic>\n";
    const kern = try buildKernel(
        "hint8_moe_det5_build_table_dep",
        &.{ "OVF_IDX", "OVF_VAL", "OVF_CNT", "DEP" },
        &.{ "HT_KEY", "HT_VAL", "OVF_BLOOM", "HT_STAT" },
        hdr,
        true,
    );
    det5_build_table_dep_kernel = kern;
    return kern;
}

fn getAllocActSwKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (alloc_act_sw_kernel) |kern| return kern;
    const kern = try buildKernel("hint8_moe_alloc_act_sw", &.{"DEP"}, &.{"ACT_SW"}, "#define FUSED_MOE_MODE 48\n", false);
    alloc_act_sw_kernel = kern;
    return kern;
}

fn getDet5InitZeroKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det5_init_zero_kernel) |kern| return kern;
    const kern = try buildKernel("hint8_moe_det5_init_zero", &.{"DEP"}, &.{ "Y_ACC", "OVF_CNT" }, "#define FUSED_MOE_MODE 48\n", true);
    det5_init_zero_kernel = kern;
    return kern;
}

fn getDet5AllocOvfKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (det5_alloc_ovf_kernel) |kern| return kern;
    const kern = try buildKernel("hint8_moe_det5_alloc_ovf", &.{"DEP"}, &.{ "OVF_IDX", "OVF_VAL" }, "#define FUSED_MOE_MODE 48\n", true);
    det5_alloc_ovf_kernel = kern;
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

fn getStage1PreKernel(split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_pre_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 20\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 20\n" ++ MPP_HEADER;
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" };
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_pre_b256_splitw" else "hint8_moe_coop_stage1_pre_b256",
        ins,
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_pre_kernel[idx] = kern;
    return kern;
}

fn getStage1FastKernel(split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_fast_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 30\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 30\n" ++ MPP_HEADER;
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" };
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_fast_b256_splitw" else "hint8_moe_coop_stage1_fast_b256",
        ins,
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_fast_kernel[idx] = kern;
    return kern;
}

fn getStage1ResKernel(split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_res_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 31\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 31\n" ++ MPP_HEADER;
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "CTILES", "CTCOUNT" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "CTILES", "CTCOUNT" };
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_res_b256_splitw" else "hint8_moe_coop_stage1_res_b256",
        ins,
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_res_kernel[idx] = kern;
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

fn getStage1SplitSwigluKernel(split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_split_sw_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        "#define FUSED_MOE_MODE 25\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        "#define FUSED_MOE_MODE 25\n" ++ MPP_HEADER;
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT" };
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_split_sw_b256_splitw" else "hint8_moe_coop_stage1_split_sw_b256",
        ins,
        &.{"ACT_SW"},
        hdr,
        false,
    );
    stage1_split_sw_kernel[idx] = kern;
    return kern;
}

fn getStage1SplitSwigluDirectKernel(split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_split_sw_direct_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        "#define FUSED_MOE_MODE 36\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        "#define FUSED_MOE_MODE 36\n" ++ MPP_HEADER;
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" };
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_split_sw_direct_b256_splitw" else "hint8_moe_coop_stage1_split_sw_direct_b256",
        ins,
        &.{"ACT_SW"},
        hdr,
        false,
    );
    stage1_split_sw_direct_kernel[idx] = kern;
    return kern;
}

fn getStage1DirectFusedKernel(pipe_mode: bool, split_w: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(split_w);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    const ins: []const [*:0]const u8 = if (split_w)
        &.{ "XQ", "W_LO", "W_HI", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" }
    else
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" };
    if (pipe_mode) {
        if (stage1_direct_fused_pipe_kernel[idx]) |kern| return kern;
        const hdr: [*:0]const u8 = if (split_w)
            "#define FUSED_MOE_MODE 37\n#define M37_PIPE 1\n#define SPLIT_W 1\n" ++ SIGN_LUT_HEADER ++ MPP_HEADER
        else
            "#define FUSED_MOE_MODE 37\n#define M37_PIPE 1\n" ++ SIGN_LUT_HEADER ++ MPP_HEADER;
        const kern = try buildKernel(
            if (split_w) "hint8_moe_coop_stage1_direct_fused_pipe_b256_splitw" else "hint8_moe_coop_stage1_direct_fused_pipe_b256",
            ins,
            &.{ "ACT_Q", "ACT_S" },
            hdr,
            false,
        );
        stage1_direct_fused_pipe_kernel[idx] = kern;
        return kern;
    }
    if (stage1_direct_fused_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (split_w)
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 37\n#define SPLIT_W 1\n" ++ MPP_HEADER
    else
        SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 37\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        if (split_w) "hint8_moe_coop_stage1_direct_fused_b256_splitw" else "hint8_moe_coop_stage1_direct_fused_b256",
        ins,
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    stage1_direct_fused_kernel[idx] = kern;
    return kern;
}

fn getStage1SplitSwigluDirectStripedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_split_sw_direct_striped_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 36\n#define E_RANGE_T 1\n#define INPLACE_SW 1\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_split_sw_direct_striped_b256",
        &.{ "XQ", "W_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP", "EXPERT_TILE_OFF", "E_RANGE", "ACT_SW_IN", "DEP" },
        &.{"SYNC_OUT"},
        hdr,
        false,
    );
    stage1_split_sw_direct_striped_kernel = kern;
    return kern;
}

fn moeRqFastLevel() u8 {
    const v = parseEnvInt("TNX_MOE_RQ_FAST", 0);
    if (v >= 2) return 2;
    if (v > 0) return 1;
    return 0;
}

fn getRotQuant256DepKernel(rq_fast: u8) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @min(@as(usize, rq_fast), 2);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_quant256_dep_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = switch (idx) {
        2 => SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\n#define RQ_FAST 2\n",
        1 => SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\n#define RQ_FAST 1\n",
        else => SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\n",
    };
    const kname: [*:0]const u8 = switch (idx) {
        2 => "hint8_moe_rot_quant256_fast2_dep",
        1 => "hint8_moe_rot_quant256_fast_dep",
        else => "hint8_moe_rot_quant256_dep",
    };
    const kern = try buildKernel(
        kname,
        &.{ "ACT_SW", "DEP" },
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    rot_quant256_dep_kernel[idx] = kern;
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

fn getRotQuant256Fast2Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_quant256_fast2_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = SIGN_LUT_HEADER ++ "#define FUSED_MOE_MODE 26\n#define RQ_FAST 2\n";
    const kern = try buildKernel(
        "hint8_moe_rot_quant256_fast2",
        &.{"ACT_SW"},
        &.{ "ACT_Q", "ACT_S" },
        hdr,
        false,
    );
    rot_quant256_fast2_kernel = kern;
    return kern;
}

fn getStage1Hint4lInlineKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (stage1_hint4l_inline_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 49\n" ++ MPP_HEADER ++ "\n" ++ H4L_LUT_HEADER;
    const kern = try buildKernel(
        "hint8_moe_coop_stage1_hint4l_inline_b256",
        &.{ "XQ", "W_Q", "W_M", "XS", "WS", "TILES", "TCOUNT", "RMAP" },
        &.{"ACT_SW"},
        hdr,
        false,
    );
    stage1_hint4l_inline_kernel = kern;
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

fn resolvePairFlag(raw: c_int) c_int {
    return if (raw == 2) 2 else 1;
}

pub const PairTilesOut = struct {
    tiles: mlx.mlx_array,
    count: mlx.mlx_array,

    pub fn deinit(self: *PairTilesOut) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.count);
    }
};

pub fn buildPairTiles(tiles: mlx.mlx_array, tcount: mlx.mlx_array, out_max_tiles: c_int, st: mlx.mlx_stream) !PairTilesOut {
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

fn stage2DetTopKLimit(det: c_int) c_int {
    return switch (det) {
        1 => 8,
        2, 4, 5 => 15,
        else => 0,
    };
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

fn getSwigluQuantSkKernel(wrow: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (wrow) {
        if (swiglu_quant_sk_wrow_kernel) |kern| return kern;
        const kern = try buildKernel(
            "hint8_moe_swiglu_quant_from_splitk_wrow",
            &.{ "PARTIALS", "WS" },
            &.{ "ACT_Q", "ACT_S" },
            "#define FUSED_MOE_MODE 53\n#define WROW 1\n" ++ SIGN_LUT_HEADER,
            false,
        );
        swiglu_quant_sk_wrow_kernel = kern;
        return kern;
    }
    if (swiglu_quant_sk_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_swiglu_quant_from_splitk",
        &.{"PARTIALS"},
        &.{ "ACT_Q", "ACT_S" },
        "#define FUSED_MOE_MODE 53\n#define WROW 0\n" ++ SIGN_LUT_HEADER,
        false,
    );
    swiglu_quant_sk_kernel = kern;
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

fn getSwigluRotDepKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (swiglu_rot_dep_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_swiglu_rot_dep",
        &.{ "Y1", "DEP" },
        &.{"ACT_ROT"},
        "#define FUSED_MOE_MODE 6\n" ++ SIGN_LUT_HEADER,
        false,
    );
    swiglu_rot_dep_kernel = kern;
    return kern;
}

fn getRotHint8OnlyKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_only_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_rot_only",
        &.{"Y1"},
        &.{"ACT_ROT"},
        "#define FUSED_MOE_MODE 6\n#define ROT_ONLY 1\n" ++ SIGN_LUT_HEADER,
        false,
    );
    rot_only_kernel = kern;
    return kern;
}

fn getRouteTilesKernel(emit_expert_off: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(emit_expert_off);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (route_tiles_kernel[idx]) |kern| return kern;
    const outs: []const [*:0]const u8 = if (emit_expert_off)
        &.{ "TILES", "TCOUNT", "RMAP", "ORDER", "EXPERT_TILE_OFF" }
    else
        &.{ "TILES", "TCOUNT", "RMAP", "ORDER" };
    const hdr: [*:0]const u8 = if (emit_expert_off)
        "#define FUSED_MOE_MODE 7\n#define EMIT_EXPERT_OFF 1\n#include <metal_atomic>\n"
    else
        "#define FUSED_MOE_MODE 7\n#include <metal_atomic>\n";
    const kern = try buildKernel(
        if (emit_expert_off) "hint8_moe_route_tiles_exp_off_b256" else "hint8_moe_route_tiles_b256",
        &.{"INDS"},
        outs,
        hdr,
        false,
    );
    route_tiles_kernel[idx] = kern;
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

fn getRouteScanKernel(emit_expert_off: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = @intFromBool(emit_expert_off);
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (route_scan_kernel[idx]) |kern| return kern;
    const outs: []const [*:0]const u8 = if (emit_expert_off)
        &.{ "TILES", "TCOUNT", "TG_BASE", "EXPERT_TILE_OFF" }
    else
        &.{ "TILES", "TCOUNT", "TG_BASE" };
    const hdr: [*:0]const u8 = if (emit_expert_off)
        "#define FUSED_MOE_MODE 9\n#define EMIT_EXPERT_OFF 1\n"
    else
        "#define FUSED_MOE_MODE 9\n";
    const kern = try buildKernel(
        if (emit_expert_off) "hint8_moe_route_scan_exp_off_b256" else "hint8_moe_route_scan_b256",
        &.{"TG_CNT"},
        outs,
        hdr,
        false,
    );
    route_scan_kernel[idx] = kern;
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

fn getGroupSmallMKernel(sort_desc: bool, emit_inv: bool) !mlx.mlx_fast_metal_kernel {
    const idx: usize = (@as(usize, @intFromBool(emit_inv)) << 1) | @as(usize, @intFromBool(sort_desc));
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (group_small_m_kernel[idx]) |kern| return kern;
    const hdr: [*:0]const u8 = if (emit_inv) (if (sort_desc)
        "#define FUSED_MOE_MODE 11\n#define SORT_DESC 1\n#define EMIT_INV 1\n#include <metal_atomic>\n"
    else
        "#define FUSED_MOE_MODE 11\n#define EMIT_INV 1\n#include <metal_atomic>\n") else (if (sort_desc)
        "#define FUSED_MOE_MODE 11\n#define SORT_DESC 1\n#include <metal_atomic>\n"
    else
        "#define FUSED_MOE_MODE 11\n#include <metal_atomic>\n");
    const kname: [*:0]const u8 = if (emit_inv)
        (if (sort_desc) "hint8_moe_group_small_m_desc_inv" else "hint8_moe_group_small_m_inv")
    else
        (if (sort_desc) "hint8_moe_group_small_m_desc" else "hint8_moe_group_small_m");
    const outs: []const [*:0]const u8 = if (emit_inv)
        &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "INV_PAIR" }
    else
        &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR" };
    const kern = try buildKernel(kname, &.{"INDS"}, outs, hdr, false);
    group_small_m_kernel[idx] = kern;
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

fn getSumTopKInvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_inv_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_inv",
        &.{ "Y_PAIRS", "INV_PAIR" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 13\n#define USE_INV_PAIR 1\n",
        false,
    );
    sum_topk_inv_kernel = kern;
    return kern;
}

fn getSumTopKInvDepKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_inv_dep_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_inv_dep",
        &.{ "Y_PAIRS", "INV_PAIR", "DEP" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 13\n#define USE_INV_PAIR 1\n",
        false,
    );
    sum_topk_inv_dep_kernel = kern;
    return kern;
}

fn getSumTopKV4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_v4_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_v4",
        &.{"Y_PAIRS"},
        &.{"OUT"},
        "#define FUSED_MOE_MODE 13\n#define SUM_TOPK_VEC8 1\n",
        false,
    );
    sum_topk_v4_kernel = kern;
    return kern;
}

fn getSumTopKInvV4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_inv_v4_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_inv_v4",
        &.{ "Y_PAIRS", "INV_PAIR" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 13\n#define USE_INV_PAIR 1\n#define SUM_TOPK_VEC8 1\n",
        false,
    );
    sum_topk_inv_v4_kernel = kern;
    return kern;
}

fn getSumTopKInvDepV4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_inv_dep_v4_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_inv_dep_v4",
        &.{ "Y_PAIRS", "INV_PAIR", "DEP" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 13\n#define USE_INV_PAIR 1\n#define SUM_TOPK_VEC8 1\n",
        false,
    );
    sum_topk_inv_dep_v4_kernel = kern;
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

fn getSumTopKSharedInvKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_shared_inv_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_shared_inv",
        &.{ "Y_PAIRS", "INV_PAIR", "SHARED", "GATE" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 43\n#define USE_INV_PAIR 1\n",
        false,
    );
    sum_topk_shared_inv_kernel = kern;
    return kern;
}

fn getSumTopKSharedInvDepKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_shared_inv_dep_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_shared_inv_dep",
        &.{ "Y_PAIRS", "INV_PAIR", "SHARED", "GATE", "DEP" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 43\n#define USE_INV_PAIR 1\n",
        false,
    );
    sum_topk_shared_inv_dep_kernel = kern;
    return kern;
}

fn getSumTopKSharedV4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_shared_v4_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_shared_v4",
        &.{ "Y_PAIRS", "SHARED", "GATE" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 43\n#define SUM_TOPK_VEC8 1\n",
        false,
    );
    sum_topk_shared_v4_kernel = kern;
    return kern;
}

fn getSumTopKSharedInvV4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_shared_inv_v4_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_shared_inv_v4",
        &.{ "Y_PAIRS", "INV_PAIR", "SHARED", "GATE" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 43\n#define USE_INV_PAIR 1\n#define SUM_TOPK_VEC8 1\n",
        false,
    );
    sum_topk_shared_inv_v4_kernel = kern;
    return kern;
}

fn getSumTopKSharedInvDepV4Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (sum_topk_shared_inv_dep_v4_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_sum_topk_shared_inv_dep_v4",
        &.{ "Y_PAIRS", "INV_PAIR", "SHARED", "GATE", "DEP" },
        &.{"OUT"},
        "#define FUSED_MOE_MODE 43\n#define USE_INV_PAIR 1\n#define SUM_TOPK_VEC8 1\n",
        false,
    );
    sum_topk_shared_inv_dep_v4_kernel = kern;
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

fn getRotRouterTopKGateKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (rot_router_topk_gate_kernel) |kern| return kern;
    const kern = try buildKernel(
        "hint8_moe_rot_router_topk_gate",
        &.{ "X", "W_R", "W_SG" },
        &.{ "X_ROT", "INDS", "SCORES", "S_GATE" },
        "#define FUSED_MOE_MODE 47\n" ++ SIGN_LUT_HEADER,
        false,
    );
    rot_router_topk_gate_kernel = kern;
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

fn getRouterTopKGateSmallM1tgKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (router_topk_gate_smallm_1tg_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 50\n";
    const kern = try buildKernel(
        "tnx_moe_router_topk_gate_smallm_1tg_i8",
        &.{ "XQ", "XS", "WR_Q", "WR_S", "WSG_ROT" },
        &.{ "INDS", "SCORES", "SG_LOGIT" },
        hdr,
        false,
    );
    router_topk_gate_smallm_1tg_kernel = kern;
    return kern;
}

fn getRouterTopKGateSplitNGemmKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (router_topk_gate_splitn_gemm_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 51\n" ++ MPP_HEADER;
    const kern = try buildKernel(
        "tnx_moe_router_splitn_gemm_i8",
        &.{ "XQ", "XS", "WR_Q", "WR_S" },
        &.{"LOGITS"},
        hdr,
        false,
    );
    router_topk_gate_splitn_gemm_kernel = kern;
    return kern;
}

fn getRouterTopKGateSplitNSoftmaxKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    if (router_topk_gate_splitn_softmax_kernel) |kern| return kern;
    const hdr: [*:0]const u8 = "#define FUSED_MOE_MODE 52\n";
    const kern = try buildKernel(
        "tnx_moe_router_splitn_softmax_i8",
        &.{ "LOGITS", "XQ", "XS", "WSG_ROT" },
        &.{ "INDS", "SCORES", "SG_LOGIT" },
        hdr,
        false,
    );
    router_topk_gate_splitn_softmax_kernel = kern;
    return kern;
}

pub const GroupSmallMOut = struct {
    active_exp: mlx.mlx_array,
    exp_off: mlx.mlx_array,
    num_active: mlx.mlx_array,
    sorted_pair: mlx.mlx_array,
    max_u: c_int,
    inv_pair: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *GroupSmallMOut) void {
        _ = mlx.mlx_array_free(self.active_exp);
        _ = mlx.mlx_array_free(self.exp_off);
        _ = mlx.mlx_array_free(self.num_active);
        _ = mlx.mlx_array_free(self.sorted_pair);
        if (self.inv_pair.ctx != null) _ = mlx.mlx_array_free(self.inv_pair);
    }
};

fn moeGroupSmallMImpl(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    emit_inv: bool,
    st: mlx.mlx_stream,
) !GroupSmallMOut {
    if (e_cnt < 1 or e_cnt > 256 or total_pairs < 1 or total_pairs > 1024) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds_u32);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(inds_u32) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
    var inds_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_u);
    if (ind_dt == .uint32) {
        try mlx.check(mlx.mlx_array_set(&inds_u, inds_u32));
    } else {
        try mlx.check(mlx.mlx_astype(&inds_u, inds_u32, .uint32, st));
    }
    var inds_1d = mlx.mlx_array{ .ctx = null };
    defer if (inds_1d.ctx != null) {
        _ = mlx.mlx_array_free(inds_1d);
    };
    const inds_in = if (mlx.mlx_array_ndim(inds_u) != 1) blk_flat: {
        inds_1d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&inds_1d, inds_u, &[_]c_int{total_pairs}, 1, st));
        break :blk_flat inds_1d;
    } else inds_u;

    const max_u = @min(e_cnt, total_pairs);
    const kern = try getGroupSmallMKernel(moeGroupDescEnabled(), emit_inv);
    const key = GroupSmallMCfgKey{ .total_pairs = total_pairs, .e_cnt = e_cnt, .max_u = max_u, .emit_inv = emit_inv };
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
        if (emit_inv) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pair_sh, 1, .uint32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E", e_cnt));
        try g_group_sm_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{inds_in};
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
    var inv_pair: mlx.mlx_array = .{ .ctx = null };
    errdefer if (inv_pair.ctx != null) {
        _ = mlx.mlx_array_free(inv_pair);
    };
    try mlx.check(mlx.mlx_vector_array_get(&active_exp, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&exp_off, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&num_active, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&sorted_pair, ov, 3));
    if (emit_inv) {
        inv_pair = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&inv_pair, ov, 4));
    }
    return .{
        .active_exp = active_exp,
        .exp_off = exp_off,
        .num_active = num_active,
        .sorted_pair = sorted_pair,
        .max_u = max_u,
        .inv_pair = inv_pair,
    };
}

/// Groups up to 1024 `(token, topk)` pairs by unique expert index (`E <= 256`).
pub fn moeGroupSmallM(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    st: mlx.mlx_stream,
) !GroupSmallMOut {
    return moeGroupSmallMImpl(inds_u32, total_pairs, e_cnt, false, st);
}

/// Groups up to 1024 `(token, topk)` pairs by unique expert index (`E <= 256`) and also emits
/// `inv_pair [total_pairs]` u32 (`inv_pair[orig_pair] = p_sorted`) for coalesced `y2_sorted` MoE Stage-2.
pub fn moeGroupSmallMWithInv(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    st: mlx.mlx_stream,
) !GroupSmallMOut {
    return moeGroupSmallMImpl(inds_u32, total_pairs, e_cnt, true, st);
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

fn moeSumTopKImpl(
    y_pairs: mlx.mlx_array,
    inv_pair_opt: ?mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or k_out < 1 or topk < 1) return error.TurboNaxBadShape;
    if (y_pairs.ctx == null) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(y_pairs);
    if (in_dt != .float32 and in_dt != .bfloat16 and in_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    if (dep_opt) |d_arr| {
        if (d_arr.ctx == null) return error.TurboNaxBadShape;
    }

    const total_pairs = m_rows * topk;
    var y_2d = mlx.mlx_array{ .ctx = null };
    defer if (y_2d.ctx != null) {
        _ = mlx.mlx_array_free(y_2d);
    };
    const ysh = mlx.getShape(y_pairs);
    const y_in: mlx.mlx_array = if (ysh.len == 2 and ysh[0] == total_pairs and ysh[1] == k_out)
        y_pairs
    else if (ysh.len == 3 and ysh[0] == m_rows and ysh[1] == topk and ysh[2] == k_out) blk_y2d: {
        y_2d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&y_2d, y_pairs, &[_]c_int{ total_pairs, k_out }, 2, st));
        break :blk_y2d y_2d;
    } else {
        return error.TurboNaxBadShape;
    };

    var inv_1d = mlx.mlx_array{ .ctx = null };
    defer if (inv_1d.ctx != null) {
        _ = mlx.mlx_array_free(inv_1d);
    };
    const inv_in: ?mlx.mlx_array = if (inv_pair_opt) |inv_arr| blk_inv: {
        if (inv_arr.ctx == null) return error.TurboNaxBadShape;
        if (mlx.mlx_array_dtype(inv_arr) != .uint32) return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(inv_arr) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
        if (mlx.mlx_array_ndim(inv_arr) != 1) {
            inv_1d = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&inv_1d, inv_arr, &[_]c_int{total_pairs}, 1, st));
            break :blk_inv inv_1d;
        }
        break :blk_inv inv_arr;
    } else null;
    if (inv_in == null and dep_opt != null) return error.TurboNaxBadShape;

    const use_v4 = sumTopKV4Enabled() and @rem(k_out, 8) == 0 and topk <= 8 and (in_dt == .bfloat16 or in_dt == .float16);
    const kern = if (use_v4)
        (if (inv_in != null)
            (if (dep_opt != null) try getSumTopKInvDepV4Kernel() else try getSumTopKInvV4Kernel())
        else
            try getSumTopKV4Kernel())
    else if (inv_in != null)
        (if (dep_opt != null) try getSumTopKInvDepKernel() else try getSumTopKInvKernel())
    else
        try getSumTopKKernel();
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    const osh = [_]c_int{ m_rows, k_out };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &osh, 2, out_dt));
    if (use_v4) {
        const c8_tot = @divExact(k_out, 8);
        const tg_x = @min(@as(c_int, 256), @divTrunc(c8_tot + 31, 32) * 32);
        const grid_x = @divTrunc(c8_tot + tg_x - 1, tg_x) * tg_x;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, grid_x, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, tg_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "IN_T", in_dt));
    } else {
        const grid_x = @divTrunc(k_out + 255, 256) * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, grid_x, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, 256, 1, 1));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "K_OUT", k_out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "TOPK", topk));

    const ins3 = [_]mlx.mlx_array{ y_in, inv_in orelse y_in, dep_opt orelse y_in };
    const n_ins: usize = if (inv_in != null) (if (dep_opt != null) 3 else 2) else 1;
    const iv = mlx.mlx_vector_array_new_data(&ins3, n_ins);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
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
    return moeSumTopKImpl(y_pairs, null, null, m_rows, k_out, topk, out_dt, st);
}

/// Deterministic float32-accumulated reduction of coalesced `Y_PAIRS_SORTED [M * TOPK, K_OUT]`
/// indexed via `INV_PAIR [M * TOPK]` u32 (`row_idx = INV_PAIR[tok * TOPK + k]`) -> `OUT [M, K_OUT]`.
/// 0-ULP bit-exact to `moeSumTopK`.
pub fn moeSumTopKInv(
    y_pairs_sorted: mlx.mlx_array,
    inv_pair: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeSumTopKImpl(y_pairs_sorted, inv_pair, null, m_rows, k_out, topk, out_dt, st);
}

/// Same as `moeSumTopKInv`, binding an optional Metal buffer dependency `dep_opt` (e.g., hybrid Hot-Stage-2 `SYNC`)
/// as a true MLX kernel input so intra-encoder barriers and cross-encoder fences order reads after in-place writes.
pub fn moeSumTopKInvWithDep(
    y_pairs_sorted: mlx.mlx_array,
    inv_pair: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeSumTopKImpl(y_pairs_sorted, inv_pair, dep_opt, m_rows, k_out, topk, out_dt, st);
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

fn moeSumTopKWithSharedImpl(
    y_pairs: mlx.mlx_array,
    inv_pair_opt: ?mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or k_out < 4 or @rem(k_out, 4) != 0 or topk < 1) return error.TurboNaxBadShape;
    if (y_pairs.ctx == null or shared_down.ctx == null or gate_logit.ctx == null) return error.TurboNaxBadShape;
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
    if (dep_opt) |d_arr| {
        if (d_arr.ctx == null) return error.TurboNaxBadShape;
    }

    const total_pairs = m_rows * topk;
    var y_2d = mlx.mlx_array{ .ctx = null };
    defer if (y_2d.ctx != null) {
        _ = mlx.mlx_array_free(y_2d);
    };
    const ysh = mlx.getShape(y_pairs);
    const y_in: mlx.mlx_array = if (ysh.len == 2 and ysh[0] == total_pairs and ysh[1] == k_out)
        y_pairs
    else if (ysh.len == 3 and ysh[0] == m_rows and ysh[1] == topk and ysh[2] == k_out) blk_y2d: {
        y_2d = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&y_2d, y_pairs, &[_]c_int{ total_pairs, k_out }, 2, st));
        break :blk_y2d y_2d;
    } else {
        return error.TurboNaxBadShape;
    };
    const sh_sh = mlx.getShape(shared_down);
    if (sh_sh.len != 2 or sh_sh[0] != m_rows or sh_sh[1] != k_out) return error.TurboNaxBadShape;
    if (mlx.mlx_array_size(gate_logit) != @as(usize, @intCast(m_rows))) return error.TurboNaxBadShape;

    var inv_1d = mlx.mlx_array{ .ctx = null };
    defer if (inv_1d.ctx != null) {
        _ = mlx.mlx_array_free(inv_1d);
    };
    const inv_in: ?mlx.mlx_array = if (inv_pair_opt) |inv_arr| blk_inv: {
        if (inv_arr.ctx == null) return error.TurboNaxBadShape;
        if (mlx.mlx_array_dtype(inv_arr) != .uint32) return error.TurboNaxBadShape;
        if (mlx.mlx_array_size(inv_arr) != @as(usize, @intCast(total_pairs))) return error.TurboNaxBadShape;
        if (mlx.mlx_array_ndim(inv_arr) != 1) {
            inv_1d = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&inv_1d, inv_arr, &[_]c_int{total_pairs}, 1, st));
            break :blk_inv inv_1d;
        }
        break :blk_inv inv_arr;
    } else null;
    if (inv_in == null and dep_opt != null) return error.TurboNaxBadShape;

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    const gsh = mlx.getShape(gate_logit);
    if (gsh.len == 1 and gsh[0] == m_rows) {
        try mlx.check(mlx.mlx_array_set(&gate_1d, gate_logit));
    } else {
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, st));
    }

    const use_v4 = sumTopKV4Enabled() and @rem(k_out, 8) == 0 and topk <= 8 and (in_dt == .bfloat16 or in_dt == .float16);
    const kern = if (use_v4)
        (if (inv_in != null)
            (if (dep_opt != null) try getSumTopKSharedInvDepV4Kernel() else try getSumTopKSharedInvV4Kernel())
        else
            try getSumTopKSharedV4Kernel())
    else if (inv_in != null)
        (if (dep_opt != null) try getSumTopKSharedInvDepKernel() else try getSumTopKSharedInvKernel())
    else
        try getSumTopKSharedKernel();
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    const osh = [_]c_int{ m_rows, k_out };
    const tg_x: c_int = if (use_v4) blk_tg8: {
        const c8_tot = @divExact(k_out, 8);
        break :blk_tg8 @min(@as(c_int, 256), @divTrunc(c8_tot + 31, 32) * 32);
    } else @min(@as(c_int, 256), @divExact(k_out, 4));
    const vec_tot: c_int = if (use_v4) @divExact(k_out, 8) else @divExact(k_out, 4);
    const grid_x = @divTrunc(vec_tot + tg_x - 1, tg_x) * tg_x;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &osh, 2, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(kcfg, grid_x, m_rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(kcfg, tg_x, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "T", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "IN_T", in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "SH_T", sh_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "GT_T", gt_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "K_OUT", k_out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "TOPK", topk));

    const ins_plain = [_]mlx.mlx_array{ y_in, shared_down, gate_1d };
    const ins_inv = [_]mlx.mlx_array{ y_in, inv_in orelse y_in, shared_down, gate_1d, dep_opt orelse y_in };
    const iv = if (inv_in != null)
        mlx.mlx_vector_array_new_data(&ins_inv, if (dep_opt != null) 5 else 4)
    else
        mlx.mlx_vector_array_new_data(&ins_plain, ins_plain.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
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
    return moeSumTopKWithSharedImpl(y_pairs, null, null, shared_down, gate_logit, m_rows, k_out, topk, out_dt, st);
}

/// Fused vectorized topk reduction + shared expert sigmoid-gated residual add over coalesced
/// `Y_PAIRS_SORTED [M*topk, K]` indexed via `INV_PAIR [M*topk]` u32 (`row_idx = INV_PAIR[tok * TOPK + k]`).
/// 0-ULP bit-exact to `moeSumTopKWithShared`.
pub fn moeSumTopKWithSharedInv(
    y_pairs_sorted: mlx.mlx_array,
    inv_pair: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeSumTopKWithSharedImpl(y_pairs_sorted, inv_pair, null, shared_down, gate_logit, m_rows, k_out, topk, out_dt, st);
}

/// Same as `moeSumTopKWithSharedInv`, binding an optional Metal buffer dependency `dep_opt` (e.g., hybrid Hot-Stage-2 `SYNC`)
/// as a true MLX kernel input so intra-encoder barriers and cross-encoder fences order reads after in-place writes.
pub fn moeSumTopKWithSharedInvWithDep(
    y_pairs_sorted: mlx.mlx_array,
    inv_pair: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return moeSumTopKWithSharedImpl(y_pairs_sorted, inv_pair, dep_opt, shared_down, gate_logit, m_rows, k_out, topk, out_dt, st);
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

// Keep dispatch, deferred finalization and parity checks on the same default.
fn stage2DetMode() c_int {
    return parseEnvInt("TNX_MOE_S2_DET_I32", 2);
}

/// Returns true when `TNX_MOE_S2_DET_I32 == 5` (compact-log deterministic Stage-2 accumulator).
pub fn isDet5Active() bool {
    return stage2DetMode() == 5;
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

pub const Det5Table = struct {
    ht_key: mlx.mlx_array,
    ht_val: mlx.mlx_array,
    ovf_bloom: mlx.mlx_array,
    ht_stat: mlx.mlx_array,
};

fn buildDet5TableImpl(
    ovf_idx: mlx.mlx_array,
    ovf_val: mlx.mlx_array,
    ovf_cnt: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    st: mlx.mlx_stream,
) !Det5Table {
    const with_dep = dep_opt != null;
    const k_bt = if (with_dep) try getDet5BuildTableDepKernel() else try getDet5BuildTableKernel();
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const cfg_slot = if (with_dep) &det5_build_table_dep_cfg else &det5_build_table_cfg;
    const c_bt = cfg_slot.* orelse blk_bt: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const ht_sh = [_]c_int{524288};
        const bloom_sh = [_]c_int{4096};
        const stat_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ht_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &bloom_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &stat_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 262144, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        cfg_slot.* = c;
        break :blk_bt c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const bt_iv = if (dep_opt) |dep| blk_dep: {
        const bt_ins_dep = [_]mlx.mlx_array{ ovf_idx, ovf_val, ovf_cnt, dep };
        break :blk_dep mlx.mlx_vector_array_new_data(&bt_ins_dep, bt_ins_dep.len);
    } else blk_nodep: {
        const bt_ins = [_]mlx.mlx_array{ ovf_idx, ovf_val, ovf_cnt };
        break :blk_nodep mlx.mlx_vector_array_new_data(&bt_ins, bt_ins.len);
    };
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

pub fn buildDet5Table(
    ovf_idx: mlx.mlx_array,
    ovf_val: mlx.mlx_array,
    ovf_cnt: mlx.mlx_array,
    st: mlx.mlx_stream,
) !Det5Table {
    return buildDet5TableImpl(ovf_idx, ovf_val, ovf_cnt, null, st);
}

fn det5NoOvfZeroEnabled() bool {
    return parseEnvInt("TNX_MOE_S2_DET5_NO_OVF_ZERO", 0) != 0;
}

fn allocActSw(dep: mlx.mlx_array, total_pairs: c_int, inter: c_int, sw_dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
    const kern = try getAllocActSwKernel();
    const key = AllocStubCfgKey{ .d0 = total_pairs, .d1 = inter, .dt0 = sw_dt, .dt1 = .uint32, .kind = 0 };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_alloc_stub_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const osh = [_]c_int{ total_pairs, inter };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, sw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 1, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 1, 1, 1));
        try g_alloc_stub_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{dep};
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

fn det5InitZero(dep: mlx.mlx_array, m_rows: c_int, k_dim: c_int, st: mlx.mlx_stream) !struct { y_acc: mlx.mlx_array, ovf_cnt: mlx.mlx_array } {
    const kern = try getDet5InitZeroKernel();
    const key = AllocStubCfgKey{ .d0 = m_rows, .d1 = k_dim, .dt0 = .int32, .dt1 = .uint32, .kind = 1 };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_alloc_stub_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const ysh = [_]c_int{ m_rows, k_dim };
        const csh = [_]c_int{8};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ysh, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &csh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 1, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 1, 1, 1));
        try g_alloc_stub_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{dep};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
    var y_acc = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_acc);
    var ovf_cnt = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ovf_cnt);
    try mlx.check(mlx.mlx_vector_array_get(&y_acc, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ovf_cnt, ov, 1));
    return .{ .y_acc = y_acc, .ovf_cnt = ovf_cnt };
}

fn det5AllocOvf(dep: mlx.mlx_array, st: mlx.mlx_stream) !struct { ovf_idx: mlx.mlx_array, ovf_val: mlx.mlx_array } {
    const kern = try getDet5AllocOvfKernel();
    const key = AllocStubCfgKey{ .d0 = 262144, .d1 = 262144, .dt0 = .uint32, .dt1 = .int32, .kind = 2 };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_alloc_stub_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const ovf_sh = [_]c_int{262144};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 1, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 1, 1, 1));
        try g_alloc_stub_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{dep};
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, st));
    var ovf_idx = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ovf_idx);
    var ovf_val = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ovf_val);
    try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ovf_val, ov, 1));
    return .{ .ovf_idx = ovf_idx, .ovf_val = ovf_val };
}

fn addDetI32OvfOnlyOutputs(c: mlx.mlx_fast_metal_kernel_config) !void {
    const ovf_sh = [_]c_int{262144};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .int32));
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

pub fn addDetI32Outputs(c: mlx.mlx_fast_metal_kernel_config, m_rows: c_int, k_dim: c_int, det_mode: u8) !void {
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
        const ovf_sh = [_]c_int{262144};
        const cnt_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &cnt_sh, 1, .uint32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
}

pub fn dispatchDetI32Finalize(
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
    expert_off: mlx.mlx_array = .{ .ctx = null },
    max_tiles: c_int,

    pub fn deinit(self: *RouteTilesOut) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.count);
        _ = mlx.mlx_array_free(self.rmap);
        _ = mlx.mlx_array_free(self.order);
        if (self.expert_off.ctx != null) _ = mlx.mlx_array_free(self.expert_off);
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
    return moeRouteTilesB256BmImpl(inds_u32, total_pairs, e_cnt, topk, bm_tile, false, st);
}

/// Same as `moeRouteTilesB256Bm`, ordering experts `0..E-1` ascending and emitting `expert_off [E + 1] uint32`
/// (`[expert_off[e_lo], expert_off[e_hi])` contiguous tile slice per expert strip, zero CPU-GPU sync).
pub fn moeRouteTilesB256BmWithExpertOff(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !RouteTilesOut {
    return moeRouteTilesB256BmImpl(inds_u32, total_pairs, e_cnt, topk, bm_tile, true, st);
}

fn moeRouteTilesB256BmImpl(
    inds_u32: mlx.mlx_array,
    total_pairs: c_int,
    e_cnt: c_int,
    topk: c_int,
    bm_tile: c_int,
    emit_expert_off: bool,
    st: mlx.mlx_stream,
) !RouteTilesOut {
    if (e_cnt < 1 or e_cnt > 256 or topk < 1 or total_pairs < 1) return error.TurboNaxBadShape;
    if (bm_tile != 32 and bm_tile != 64 and bm_tile != 128) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(inds_u32) != .uint32) return error.TurboNaxBadShape;
    const bm: c_int = bm_tile;
    const max_tiles = @divTrunc(total_pairs + bm - 1, bm) + @min(e_cnt, total_pairs);
    const exp_sh = [_]c_int{e_cnt + 1};

    if (total_pairs <= 8192) {
        const kern = try getRouteTilesKernel(emit_expert_off);
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);

        const tile_sh = [_]c_int{max_tiles * 4};
        const one_sh = [_]c_int{1};
        const pair_sh = [_]c_int{total_pairs};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tile_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &pair_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &pair_sh, 1, .uint32));
        if (emit_expert_off) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &exp_sh, 1, .uint32));
        }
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
        var expert_off: mlx.mlx_array = .{ .ctx = null };
        errdefer if (expert_off.ctx != null) {
            _ = mlx.mlx_array_free(expert_off);
        };
        try mlx.check(mlx.mlx_vector_array_get(&tiles, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&count, ov, 1));
        try mlx.check(mlx.mlx_vector_array_get(&rmap, ov, 2));
        try mlx.check(mlx.mlx_vector_array_get(&order, ov, 3));
        if (emit_expert_off) {
            expert_off = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&expert_off, ov, 4));
        }
        return .{ .tiles = tiles, .count = count, .rmap = rmap, .order = order, .expert_off = expert_off, .max_tiles = max_tiles };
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
    var expert_off: mlx.mlx_array = .{ .ctx = null };
    errdefer if (expert_off.ctx != null) {
        _ = mlx.mlx_array_free(expert_off);
    };
    {
        const kern = try getRouteScanKernel(emit_expert_off);
        const kcfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tile_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &one_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &tg_sh, 1, .uint32));
        if (emit_expert_off) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &exp_sh, 1, .uint32));
        }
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
        if (emit_expert_off) {
            expert_off = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&expert_off, ov, 3));
        }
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

    return .{ .tiles = tiles, .count = count, .rmap = rmap, .order = order, .expert_off = expert_off, .max_tiles = max_tiles };
}

fn swigluRotHint8Impl(
    y1: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const sh = mlx.getShape(y1);
    if (sh.len != 2 or sh[0] < 1 or sh[1] < 512 or @rem(sh[1], 512) != 0) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(y1);
    if (in_dt != .bfloat16 and in_dt != .float16 and in_dt != .float32) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    if (dep_opt) |d_arr| {
        if (d_arr.ctx == null) return error.TurboNaxBadShape;
    }
    const total_pairs = sh[0];
    const inter = @divExact(sh[1], 2);
    const nb_inter = @divExact(inter, 256);

    const kern = if (dep_opt != null) try getSwigluRotDepKernel() else try getSwigluRotKernel();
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

    const ins2 = [_]mlx.mlx_array{ y1, dep_opt orelse y1 };
    const in_vec = mlx.mlx_vector_array_new_data(&ins2, if (dep_opt != null) 2 else 1);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_rot);
    try mlx.check(mlx.mlx_vector_array_get(&act_rot, out_vec, 0));
    return act_rot;
}

/// Fused SwiGLU (`y1 [total_pairs, 2 * inter]`) + `splitmix64` sign + `H=256` FWHT -> pre-rotated `act_rot [total_pairs, inter]` (`out_dt`).
pub fn swigluRotHint8(
    y1: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return swigluRotHint8Impl(y1, null, out_dt, st);
}

/// Same as `swigluRotHint8`, binding an optional Metal buffer dependency `dep_opt` (e.g., hybrid Hot-Stage-1 `SYNC`)
/// as a true MLX kernel input so intra-encoder barriers and cross-encoder fences order reads after in-place writes.
pub fn swigluRotHint8WithDep(
    y1: mlx.mlx_array,
    dep_opt: ?mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    return swigluRotHint8Impl(y1, dep_opt, out_dt, st);
}

/// Lightweight H256 rotation-only kernel (`act [total_pairs, inter]` -> `act_rot [total_pairs, inter]`):
/// applies exact `splitmix64` sign + `H=256` FWHT matching `swigluRotHint8` bit-for-bit, at half the DRAM read
/// when Stage 1 has already fused SwiGLU.
pub fn rotHint8Only(
    act: mlx.mlx_array,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    const sh = mlx.getShape(act);
    if (sh.len != 2 or sh[0] < 1 or sh[1] < 256 or @rem(sh[1], 256) != 0) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(act);
    if (in_dt != .bfloat16 and in_dt != .float16 and in_dt != .float32) return error.TurboNaxBadShape;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return error.TurboNaxBadShape;
    const total_pairs = sh[0];
    const inter = sh[1];
    const nb_inter = @divExact(inter, 256);

    const kern = try getRotHint8OnlyKernel();
    const key = SwigluRotCfgKey{ .total_pairs = total_pairs, .inter = inter, .in_dt = in_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_rot_only_cfgs.get(key) orelse blk_cfg: {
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
        try g_rot_only_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins1 = [_]mlx.mlx_array{act};
    const in_vec = mlx.mlx_vector_array_new_data(&ins1, 1);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_rot = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_rot);
    try mlx.check(mlx.mlx_vector_array_get(&act_rot, out_vec, 0));
    return act_rot;
}

fn getOrCreateRotQuant256Cfg(
    total_pairs: c_int,
    inter: c_int,
    in_dt: mlx.mlx_dtype,
    rq_fast: u8,
    with_dep: bool,
) !mlx.mlx_fast_metal_kernel_config {
    const nb_inter = @divExact(inter, 256);
    const rq_key = RotQuant256CfgKey{ .total_pairs = total_pairs, .inter = inter, .in_dt = in_dt, .rq_fast = rq_fast, .with_dep = with_dep };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const c_rq = g_rot_quant256_cfgs.get(rq_key) orelse blk_rq: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        const ssh = [_]c_int{ nb_inter, total_pairs };
        const rq_grid_x: c_int = switch (rq_fast) {
            2 => @divTrunc(total_pairs + 63, 64) * 256,
            1 => @divTrunc(total_pairs + 31, 32) * 256,
            else => @divTrunc(total_pairs + 7, 8) * 256,
        };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, rq_grid_x, nb_inter, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IN_T", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try g_rot_quant256_cfgs.put(std.heap.c_allocator, rq_key, c);
        break :blk_rq c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
    return c_rq;
}

/// Runs `FUSED_MOE_MODE == 26` (`splitmix64` sign + `H=256` FWHT + symmetric INT8 quantization)
/// over `[total_pairs, inter]` `act_sw` (`sw_dt`) -> `QuantI8 { q, s }`.
pub fn rotQuant256(
    act_sw: mlx.mlx_array,
    total_pairs: c_int,
    inter: c_int,
    sw_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !QuantI8 {
    if (total_pairs < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const rq_fast = moeRqFastLevel();
    const k_rq = switch (rq_fast) {
        2 => try getRotQuant256Fast2Kernel(),
        1 => try getRotQuant256FastKernel(),
        else => try getRotQuant256Kernel(),
    };
    const c_rq = try getOrCreateRotQuant256Cfg(total_pairs, inter, sw_dt, rq_fast, false);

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

/// Fused Stage-1 double-buffered inline HINT4L (`L4G16-H256-B256F`) NAX GEMM (`BM=64, BN=64, BK=64, NSG=8`)
/// + SwiGLU (`ACT_SW` `bfloat16`, `MODE 49`) followed by `rotQuant256` (`MODE 26`) -> `QuantI8 { q, s }`.
pub fn coopGemmStage1Hint4lInlineSwigluQuantB256(
    xq: mlx.mlx_array,
    w_q: mlx.mlx_array,
    w_m: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    is_mapped: bool,
    tile_pair: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    if (total_pairs < 1 or max_tiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (tile_pair != 1 and tile_pair != 2) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_q) != .uint8 or mlx.mlx_array_dtype(w_m) != .uint64 or mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) {
        return error.TurboNaxBadShape;
    }
    const wq_sh = mlx.getShape(w_q);
    const wm_sh = mlx.getShape(w_m);
    const ws_sh = mlx.getShape(ws);
    if (wq_sh.len != 3 or wq_sh[0] < 1 or wq_sh[1] != 2 * inter or wq_sh[2] != @divExact(k_dim, 2)) {
        return error.TurboNaxBadShape;
    }
    const e_cnt = wq_sh[0];
    const kg = @divExact(k_dim, 256);
    if (wm_sh.len != 3 or wm_sh[0] != e_cnt or wm_sh[1] != 2 * inter or wm_sh[2] != kg) {
        return error.TurboNaxBadShape;
    }
    if (ws_sh.len != 3 or ws_sh[0] != e_cnt or ws_sh[1] != 2 * inter or ws_sh[2] != kg) {
        return error.TurboNaxBadShape;
    }

    const pt_max: c_int = if (tile_pair == 2) @min(max_tiles, @divTrunc(total_pairs + 127, 128) + @min(e_cnt, total_pairs)) else max_tiles;
    var pt_out: ?PairTilesOut = if (tile_pair == 2) try buildPairTiles(tiles, tcount, pt_max, st) else null;
    defer if (pt_out) |*pt| pt.deinit();
    const tiles_use = if (pt_out) |pt| pt.tiles else tiles;
    const tcount_use = if (pt_out) |pt| pt.count else tcount;

    const fast_silu = (parseEnvInt("TNX_MOE_S1_FAST_SILU", 0) != 0);
    const kern = try getStage1Hint4lInlineKernel();
    const cfg_key = Stage1Hint4lInlineCfgKey{
        .total_pairs = total_pairs,
        .max_tiles = pt_max,
        .inter = inter,
        .k_dim = k_dim,
        .is_mapped = is_mapped,
        .fast_silu = fast_silu,
        .tile_pair = tile_pair,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage1_hint4l_inline_cfgs.get(cfg_key) orelse blk_h4l: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const sw_sh = [_]c_int{ total_pairs, inter };
        const n_tiles = @divExact(inter, 64);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sw_sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, pt_max * 256, n_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FAST_SILU", @intFromBool(fast_silu)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", tile_pair));
        try g_stage1_hint4l_inline_cfgs.put(std.heap.c_allocator, cfg_key, c);
        break :blk_h4l c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_q, w_m, xs, ws, tiles_use, tcount_use, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var act_sw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act_sw);
    try mlx.check(mlx.mlx_vector_array_get(&act_sw, out_vec, 0));
    return try rotQuant256(act_sw, total_pairs, inter, .bfloat16, st);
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
    w_hi: ?mlx.mlx_array = null,
    e_half: c_int = 0,
};

fn makeStage1InVec(
    xq_in: mlx.mlx_array,
    w_lo: mlx.mlx_array,
    w_hi_opt: ?mlx.mlx_array,
    xs_in: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles_in: mlx.mlx_array,
    tcount_in: mlx.mlx_array,
    rmap_opt: ?mlx.mlx_array,
) mlx.mlx_vector_array {
    var buf: [8]mlx.mlx_array = undefined;
    var n: usize = 0;
    buf[n] = xq_in;
    n += 1;
    buf[n] = w_lo;
    n += 1;
    if (w_hi_opt) |w_hi| {
        buf[n] = w_hi;
        n += 1;
    }
    buf[n] = xs_in;
    n += 1;
    buf[n] = ws_gu;
    n += 1;
    buf[n] = tiles_in;
    n += 1;
    buf[n] = tcount_in;
    n += 1;
    if (rmap_opt) |rm| {
        buf[n] = rm;
        n += 1;
    }
    return mlx.mlx_vector_array_new_data(&buf, n);
}

/// Fused Stage-1 cooperative NAX GEMM (`BM=64`) over split gate-up weight halves
/// `w_lo [e_half, 2*inter, k_dim]` and `w_hi [E - e_half, 2*inter, k_dim]`,
/// selecting `ex < e_half` bank once outside the K-loop with zero extra dispatches.
pub fn coopGemmStage1SwigluQuantB256SplitW(
    xq: mlx.mlx_array,
    w_lo: mlx.mlx_array,
    w_hi: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    e_half: c_int,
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
    return coopGemmStage1SwigluQuantB256SplitWBm(xq, w_lo, w_hi, xs, ws_gu, e_half, tiles, tcount, rmap, total_pairs, max_tiles, inter, k_dim, is_mapped, 64, st);
}

/// Fused Stage-1 cooperative NAX GEMM over split gate-up weight halves (`w_lo`, `w_hi`)
/// with explicit tile height `bm_tile` (`32`, `64`, or `128`).
pub fn coopGemmStage1SwigluQuantB256SplitWBm(
    xq: mlx.mlx_array,
    w_lo: mlx.mlx_array,
    w_hi: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    e_half: c_int,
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
    if (e_half < 1 or inter < 256 or k_dim < 256) return error.TurboNaxBadShape;
    const w_lo_sh = mlx.getShape(w_lo);
    const w_hi_sh = mlx.getShape(w_hi);
    const ws_sh = mlx.getShape(ws_gu);
    if (w_lo_sh.len != 3 or w_lo_sh[0] != e_half or w_lo_sh[1] != 2 * inter or w_lo_sh[2] != k_dim) return error.TurboNaxBadShape;
    if (w_hi_sh.len != 3 or w_hi_sh[0] < 1 or w_hi_sh[1] != 2 * inter or w_hi_sh[2] != k_dim) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_lo) != .int8 or mlx.mlx_array_dtype(w_hi) != .int8) return error.TurboNaxBadShape;
    if (ws_sh.len != 3 or ws_sh[0] < e_half + w_hi_sh[0] or ws_sh[1] != 2 * inter or ws_sh[2] != @divExact(k_dim, 256)) return error.TurboNaxBadShape;
    return coopGemmStage1SwigluQuantB256BmOpts(xq, w_lo, xs, ws_gu, tiles, tcount, rmap, total_pairs, max_tiles, inter, k_dim, is_mapped, bm_tile, .{ .w_hi = w_hi, .e_half = e_half }, st);
}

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
    const split_w = (opts.w_hi != null);
    const e_half_key: c_int = if (split_w) opts.e_half else 0;
    const df_mode = s1DirectFusedMode();
    const use_direct_fused = is_mapped and can_pre and bm_tile == 64 and (opts.pre_override == null) and (opts.split_override == null) and (df_mode != 0);
    if (use_direct_fused) {
        const pipe_mode = (df_mode == 2) and (@rem(k_dim, 512) == 0);
        const kern_df = try getStage1DirectFusedKernel(pipe_mode, split_w);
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
            .e_half = e_half_key,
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
            if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
            try g_stage1_direct_fused_cfgs.put(std.heap.c_allocator, df_key, c);
            break :blk_df c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const df_in_vec = makeStage1InVec(xq, w_gu, opts.w_hi, xs, ws_gu, tiles, tcount, rmap);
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
        const e_cnt: c_int = if (opts.w_hi) |wh|
            (opts.e_half + (if (mlx.mlx_array_ndim(wh) >= 1) mlx.mlx_array_shape(wh)[0] else 0))
        else if (mlx.mlx_array_ndim(w_gu) >= 1)
            mlx.mlx_array_shape(w_gu)[0]
        else
            1;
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
            const p_tile_x = (parseEnvInt("TNX_MOE_S1_P_TILEX", 1) != 0);
            const fast_silu = (parseEnvInt("TNX_MOE_S1_FAST_SILU", 0) != 0);
            const sw_dt: mlx.mlx_dtype = if (parseEnvInt("TNX_MOE_S1_SW_BF16", 0) != 0) .bfloat16 else if (parseEnvInt("TNX_MOE_S1_SW_F16", 0) != 0) .float16 else .float32;
            const act_sw = if (s1_split_direct) blk_swd_run: {
                const k_sw_d = try getStage1SplitSwigluDirectKernel(split_w);
                const bn_d: c_int = if (parseEnvInt("TNX_MOE_S1_P_BN", 64) == 128) 128 else 64;
                const nsg_d_default: c_int = if (bn_d == 128) 8 else 4;
                const nsg_d_raw = parseEnvInt("TNX_MOE_S1_P_NSG", nsg_d_default);
                const nsg_d: c_int = if (bn_d == 128) 8 else if (nsg_d_raw == 8) 8 else 4;
                const pipe_raw = parseEnvInt("TNX_MOE_S1_DIRECT_PIPE", 0);
                const pipe_t: c_int = if (pipe_raw == 1) 1 else if (pipe_raw == 2) 2 else 0;
                const m36_opa = (pipe_t == 0) and (parseEnvInt("TNX_MOE_S1_M36_OPA", 0) != 0);
                const m36_overlap_raw = parseEnvInt("TNX_MOE_S1_M36_OVERLAP", 0);
                const m36_overlap: c_int = if ((pipe_t == 0 and m36_overlap_raw == 1) or (pipe_t == 1 and (m36_overlap_raw == 1 or m36_overlap_raw == 2))) m36_overlap_raw else 0;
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
                    .m36_opa = m36_opa,
                    .m36_overlap = m36_overlap,
                    .out_dt = sw_dt,
                    .e_half = e_half_key,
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
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M36_OPA", @intFromBool(m36_opa)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M36_OVERLAP_T", m36_overlap));
                    if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
                    try g_stage1_split_sw_direct_cfgs.put(std.heap.c_allocator, sw_d_key, c);
                    break :blk_swd c;
                };
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);

                const sw_in_vec = makeStage1InVec(xq, w_gu, opts.w_hi, xs, ws_gu, tiles, tcount, rmap);
                defer _ = mlx.mlx_vector_array_free(sw_in_vec);
                var sw_out_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(sw_out_vec);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&sw_out_vec, k_sw_d, sw_in_vec, c_sw_d, st));
                var sw_arr = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sw_arr);
                try mlx.check(mlx.mlx_vector_array_get(&sw_arr, sw_out_vec, 0));
                break :blk_swd_run sw_arr;
            } else blk_sw25_run: {
                const k_sw = try getStage1SplitSwigluKernel(split_w);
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
                    break :blk_s1p resolvePairFlag(s1_pair_raw);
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
                    .e_half = e_half_key,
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
                    if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
                    try g_stage1_split_sw_cfgs.put(std.heap.c_allocator, sw_key, c);
                    break :blk_sw c;
                };
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);

                const sw_in_vec = makeStage1InVec(xq_use, w_gu, opts.w_hi, xs_use, ws_gu, tiles_p, tcount_p, null);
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
            return try rotQuant256(act_sw, total_pairs, inter, sw_dt, st);
        }

        if (!split_persist and s1ResidentEnabled()) {
            const kern_res = try getStage1ResKernel(split_w);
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
                .e_half = e_half_key,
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
                if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
                try g_stage1_res_h8_cfgs.put(std.heap.c_allocator, rkey, c);
                break :blk_r c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);

            const rin_vec = makeStage1InVec(xq_use, w_gu, opts.w_hi, xs_use, ws_gu, res_chunks.tiles, res_chunks.count, null);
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
            const kern_fast = try getStage1FastKernel(split_w);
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
                .e_half = e_half_key,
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
                if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
                try g_stage1_fast_h8_cfgs.put(std.heap.c_allocator, fkey, c);
                break :blk_f c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);

            const fin_vec = makeStage1InVec(xq_use, w_gu, opts.w_hi, xs_use, ws_gu, tiles, tcount, null);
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

        const kern_pre = try getStage1PreKernel(split_w);
        const s1_pair: c_int = if (bm_tile == 64 and !persist_s1) resolvePairFlag(parseEnvInt("TNX_MOE_S1_PAIR", -1)) else 1;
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
            .e_half = e_half_key,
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
            if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
            try g_stage1_pre_h8_cfgs.put(std.heap.c_allocator, pkey, c);
            break :blk_p c;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const pin_vec = makeStage1InVec(xq_use, w_gu, opts.w_hi, xs_use, ws_gu, tiles_s1, tcount_s1, null);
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

    const kern = try getStage1CoopKernel(split_w);
    const key = Stage1CoopH8CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .inter = inter, .k_dim = k_dim, .is_mapped = is_mapped, .e_half = e_half_key };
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
        if (split_w) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_HALF", e_half_key));
        try g_stage1_coop_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const in_vec = makeStage1InVec(xq, w_gu, opts.w_hi, xs, ws_gu, tiles, tcount, rmap_use);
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

/// Fused Split-K Reduce + SwiGLU + `splitmix64` sign + FWHT256 + symmetric B256F int8 quantization (`F`):
/// sums `sk` (`2`, `4`, or `1..16`) Split-K partials (`[sk, M, 2 * inter]` or `[sk * M, 2 * inter]`)
/// in registers in fixed `s = 0..sk-1` order (exact match to `kernels/reduce.metal` -> `swigluQuantHint8` in FP32),
/// emitting `(xq [M, inter] int8, xs [inter / 256, M] f32)` in a single Metal dispatch.
pub fn swigluQuantHint8FromSplitK(
    partials: mlx.mlx_array,
    sk: c_int,
    fmt_i: bf64.Format,
    st: mlx.mlx_stream,
) !QuantI8 {
    return swigluQuantHint8FromSplitKImpl(partials, null, sk, fmt_i, false, st);
}

/// Exact BF16-boundary fused Split-K Reduce (+ optional B/R `ws[n]` row scale) + BF16 round +
/// SwiGLU + `splitmix64` sign + FWHT256 + symmetric B256F int8 quantization (`F`).
/// Sums `sk` Split-K partials (`[sk, M, 2 * inter]` or `[sk * M, 2 * inter]`) in fixed `s = 0..sk-1`
/// order matching `kernels/reduce.metal` (`reduce` when `ws_opt == null`, `reduceWrow` when `ws_opt != null`),
/// rounds both gate and up via `float(bfloat(val))` to reproduce the exact BF16 boundary of
/// `gemmI8Block(..., .bfloat16) -> swigluQuantHint8` under the canonical `TNX_MOE_SWQ_FAST=0` contract
/// (`metal::exp` + `precise::divide`; `TNX_MOE_SWQ_FAST=1` uses fast approximations and is not bit-equivalent),
/// widens to `f32`, and quantizes in one Metal dispatch (0-ULP bit-for-bit identical `q` bytes and `s` scale bits,
/// zero float atomics).
pub fn swigluQuantHint8FromSplitKExactBf16(
    partials: mlx.mlx_array,
    ws_opt: ?mlx.mlx_array,
    sk: c_int,
    fmt_i: bf64.Format,
    st: mlx.mlx_stream,
) !QuantI8 {
    return swigluQuantHint8FromSplitKImpl(partials, ws_opt, sk, fmt_i, true, st);
}

fn swigluQuantHint8FromSplitKImpl(
    partials: mlx.mlx_array,
    ws_opt: ?mlx.mlx_array,
    sk: c_int,
    fmt_i: bf64.Format,
    round_bf16: bool,
    st: mlx.mlx_stream,
) !QuantI8 {
    if (sk < 1 or sk > 16 or partials.ctx == null) return error.TurboNaxBadShape;
    const in_dt = mlx.mlx_array_dtype(partials);
    if (in_dt != .float32 and in_dt != .bfloat16 and in_dt != .float16) return error.TurboNaxBadShape;
    const sh = mlx.getShape(partials);
    var m_rows: c_int = 0;
    var w2: c_int = 0;
    var owned_2d = false;
    var part_2d = partials;
    defer if (owned_2d) {
        _ = mlx.mlx_array_free(part_2d);
    };
    if (sh.len == 3) {
        if (sh[0] != sk or sh[1] < 1) return error.TurboNaxBadShape;
        m_rows = sh[1];
        w2 = sh[2];
        if (@as(i64, sk) * @as(i64, m_rows) > std.math.maxInt(c_int)) return error.TurboNaxBadShape;
        var reshaped = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(reshaped);
        try mlx.check(mlx.mlx_reshape(&reshaped, partials, &[_]c_int{ sk * m_rows, w2 }, 2, st));
        part_2d = reshaped;
        owned_2d = true;
    } else if (sh.len == 2) {
        if (sh[0] < sk or @rem(sh[0], sk) != 0) return error.TurboNaxBadShape;
        m_rows = @divExact(sh[0], sk);
        w2 = sh[1];
    } else {
        return error.TurboNaxBadShape;
    }
    if (m_rows < 1 or w2 < 512 or @rem(w2, 2) != 0) return error.TurboNaxBadShape;
    if (@as(i64, m_rows) * 256 > std.math.maxInt(c_int)) return error.TurboNaxBadShape;
    const inter = @divExact(w2, 2);
    if (fmt_i.scale != .block or fmt_i.h != 256 or fmt_i.b != 256 or fmt_i.wrow or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const has_ws = ws_opt != null;
    if (ws_opt) |ws| {
        if (ws.ctx == null or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
        const wsh = mlx.getShape(ws);
        if (wsh.len != 1 or wsh[0] != w2) return error.TurboNaxBadShape;
    }

    var part_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part_c);
    try mlx.check(mlx.mlx_contiguous(&part_c, part_2d, false, st));

    const nseg = @divExact(inter, 256);
    const nsg: c_int = @min(nseg, 8);
    const tg_threads = nsg * 32;
    const kern = try getSwigluQuantSkKernel(has_ws);
    const key = SwigluQuantSkCfgKey{
        .m_rows = m_rows,
        .inter = inter,
        .sk = sk,
        .nsg = nsg,
        .in_dt = in_dt,
        .round_bf16 = round_bf16,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_swq_sk_h8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const qsh = [_]c_int{ m_rows, inter };
        const ssh = [_]c_int{ nseg, m_rows };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, m_rows * tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IN_T", in_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "SK", sk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG", nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROUND_BF16", @intFromBool(round_bf16)));
        try g_swq_sk_h8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [2]mlx.mlx_array{ part_c, ws_opt orelse part_c };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, if (has_ws) 2 else 1);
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

/// Persistent state for expert-striped Stage-1 `MODE 36` accumulation followed by `MODE 26` quant.
pub const StripedStage1State = struct {
    act_sw: mlx.mlx_array = .{ .ctx = null },
    sync: mlx.mlx_array = .{ .ctx = null },
    sw_dt: mlx.mlx_dtype = .float32,

    pub fn deinit(self: *StripedStage1State) void {
        if (self.act_sw.ctx != null) _ = mlx.mlx_array_free(self.act_sw);
        if (self.sync.ctx != null) _ = mlx.mlx_array_free(self.sync);
        self.* = .{};
    }
};

/// Allocates transient `[total_pairs, inter]` SwiGLU buffer once before the expert-strip loop.
pub fn stripedStage1Init(
    tcount: mlx.mlx_array,
    total_pairs: c_int,
    inter: c_int,
    st: mlx.mlx_stream,
) !StripedStage1State {
    if (total_pairs < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const sw_dt: mlx.mlx_dtype = if (parseEnvInt("TNX_MOE_S1_SW_BF16", 0) != 0) .bfloat16 else if (parseEnvInt("TNX_MOE_S1_SW_F16", 0) != 0) .float16 else .float32;
    const act_sw = try allocActSw(tcount, total_pairs, inter, sw_dt, st);
    errdefer _ = mlx.mlx_array_free(act_sw);
    var sync = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync);
    try mlx.check(mlx.mlx_array_set(&sync, tcount));
    return .{ .act_sw = act_sw, .sync = sync, .sw_dt = sw_dt };
}

/// Runs `MODE 36` (`E_RANGE_T=1`, `INPLACE_SW=1`) for expert slice `[e_lo, e_hi)` with `w_gu_slice [e_hi - e_lo, 2*inter, k_dim]`.
pub fn stripedStage1Step(
    state: *StripedStage1State,
    xq: mlx.mlx_array,
    w_gu_slice: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    expert_off: mlx.mlx_array,
    e_lo: c_int,
    e_hi: c_int,
    n_strips: c_int,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k_dim: c_int,
    st: mlx.mlx_stream,
) !void {
    if (e_lo < 0 or e_hi <= e_lo or n_strips < 1 or total_pairs < 1 or max_tiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k_dim < 256 or @rem(k_dim, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    const k_sw_d = try getStage1SplitSwigluDirectStripedKernel();
    const bn_d: c_int = if (parseEnvInt("TNX_MOE_S1_P_BN", 64) == 128) 128 else 64;
    const nsg_d_default: c_int = if (bn_d == 128) 8 else 4;
    const nsg_d_raw = parseEnvInt("TNX_MOE_S1_P_NSG", nsg_d_default);
    const nsg_d: c_int = if (bn_d == 128) 8 else if (nsg_d_raw == 8) 8 else 4;
    const p_tile_x = (parseEnvInt("TNX_MOE_S1_P_TILEX", 1) != 0);
    const fast_silu = (parseEnvInt("TNX_MOE_S1_FAST_SILU", 0) != 0);
    const pipe_raw = parseEnvInt("TNX_MOE_S1_DIRECT_PIPE", 0);
    const pipe_t: c_int = if (pipe_raw == 1) 1 else if (pipe_raw == 2) 2 else 0;
    const tile_grid: c_int = @min(max_tiles, @max(@as(c_int, 80), @divTrunc(max_tiles + n_strips - 1, n_strips) * 2));

    const sw_d_key = Stage1SplitSwigluDirectCfgKey{
        .total_pairs = total_pairs,
        .max_tiles = tile_grid,
        .inter = inter,
        .k_dim = k_dim,
        .bm_t = 64,
        .bn_t = bn_d,
        .nsg_t = nsg_d,
        .tile_x = p_tile_x,
        .fast_silu = fast_silu,
        .pipe_t = pipe_t,
        .out_dt = state.sw_dt,
        .e_half = 0,
        .e_range = true,
        .inplace_sw = true,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const c_sw_d = g_stage1_split_sw_direct_cfgs.get(sw_d_key) orelse blk_swd: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const sync_sh = [_]c_int{8};
        const n_tiles = @divExact(inter, bn_d);
        const nt_sw = nsg_d * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
        if (p_tile_x) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, tile_grid * nt_sw, n_tiles, 1));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_tiles * nt_sw, tile_grid, 1));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, nt_sw, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", state.sw_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_T", 64));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(p_tile_x)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "FAST_SILU", @intFromBool(fast_silu)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "PIPE_T", pipe_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M36_OPA", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M36_OVERLAP_T", 0));
        try g_stage1_split_sw_direct_cfgs.put(std.heap.c_allocator, sw_d_key, c);
        break :blk_swd c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const e_range_vals = [_]u32{ @intCast(e_lo), @intCast(e_hi), @intCast(tile_grid), 0, 0, 0, 0, 0 };
    const e_range_arr = mlx.mlx_array_new_data(&e_range_vals, &[_]c_int{8}, 1, .uint32);
    defer _ = mlx.mlx_array_free(e_range_arr);

    const ins = [_]mlx.mlx_array{ xq, w_gu_slice, xs, ws_gu, tiles, tcount, rmap, expert_off, e_range_arr, state.act_sw, state.sync };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, k_sw_d, in_vec, c_sw_d, st));

    var next_sync = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next_sync);
    try mlx.check(mlx.mlx_vector_array_get(&next_sync, out_vec, 0));
    _ = mlx.mlx_array_free(state.sync);
    state.sync = next_sync;
}

/// Completes striped Stage-1 by running `MODE 26` (`rot_quant256`) once after all strips and releasing `state`.
pub fn stripedStage1Finish(
    state: *StripedStage1State,
    total_pairs: c_int,
    inter: c_int,
    st: mlx.mlx_stream,
) !QuantI8 {
    defer state.deinit();
    const rq_fast = moeRqFastLevel();
    const k_rq = try getRotQuant256DepKernel(rq_fast);
    const c_rq = try getOrCreateRotQuant256Cfg(total_pairs, inter, state.sw_dt, rq_fast, true);

    const rq_ins = [_]mlx.mlx_array{ state.act_sw, state.sync };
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
        if (s2_bm_env == 128 and bm_tile >= 64) break :blk_s2bm if (s2_bm_min_pairs > 0 and total_pairs < s2_bm_min_pairs) (if (total_pairs >= 4096) @as(c_int, 64) else @as(c_int, 32)) else 128;
        break :blk_s2bm bm_tile;
    } else bm_tile;

    // DET2 has dense high/low accumulators; DET5's bounded overflow log is opt-in.
    const det_i32_raw = stage2DetMode();
    const det_i32_mode = det_i32_raw != 0;
    const det_i32_det5 = det_i32_raw == 5;
    const det_i32_sparse = det_i32_raw == 4;
    if (opts.det5_defer_out != null and !det_i32_det5) return error.TurboNaxBadShape;
    const slot_scatter_mode = !det_i32_mode and parseEnvInt("TNX_MOE_S2_SLOT_SCATTER", 0) == 1;
    const pairs_ok = @as(i64, m_rows) * topk == total_pairs and topk >= 1 and k_dim >= 4 and @rem(k_dim, 4) == 0;
    const scatter_ok = pairs_ok and inter >= 256 and @rem(inter, 256) == 0;
    const use_slot_scatter = slot_scatter_mode and pairs_ok;
    const no_atomic_explicit = s2NoAtomicExplicit();

    // Explicit deterministic requests must never fall through to float atomics.
    const det_valid = scatter_ok and topk <= stage2DetTopKLimit(det_i32_raw) and
        (!(det_i32_sparse or det_i32_det5) or @as(i64, m_rows) * @as(i64, k_dim) <= 0x7FFFFFFE);
    if (det_i32_mode and !det_valid) {
        std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: invalid TNX_MOE_S2_DET_I32={d} config (M {d}, topk {d}, pairs {d}, K {d}, inter {d})\n", .{ det_i32_raw, m_rows, topk, total_pairs, k_dim, inter });
        return error.TurboNaxSlotScatterRefused;
    }
    if (slot_scatter_mode and !scatter_ok) {
        std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: deterministic scatter needs M x topk == total_pairs, K % 4 == 0, inter % 256 == 0 (M {d}, topk {d}, pairs {d}, K {d}, inter {d})\n", .{ m_rows, topk, total_pairs, k_dim, inter });
        return error.TurboNaxSlotScatterRefused;
    }
    if (!det_i32_mode and no_atomic_explicit == true and !pairs_ok) {
        std.debug.print("turbonax: hint8_moe_fused Stage 2 refused: deterministic scatter needs M x topk == total_pairs and K a multiple of 4 (M {d}, topk {d}, pairs {d}, K {d})\n", .{ m_rows, topk, total_pairs, k_dim });
        return error.TurboNaxSortedScatterRefused;
    }
    // Narrow only after rejecting unrecognized nonzero modes.
    const det_mode_u8: u8 = @intCast(det_i32_raw);
    const use_sorted = !det_i32_mode and !use_slot_scatter and pairs_ok and
        (no_atomic_explicit orelse (!s2_direct and bm_s2 == bm_tile and m_rows >= parseEnvInt("TNX_MOE_S2_SORTED_MIN_M", 512)));
    if (use_sorted) {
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
            resolvePairFlag(parseEnvInt("TNX_MOE_S2_PAIR", -1))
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
        else if (ot_raw == 24 and (bn_t == 64 or bn_t == 128) and (nsg_t == 4 or nsg_t == 8))
            24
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
        const n_rep: c_int = if (!persist_s2 and s2_pair == 1 and tile_x and bm_s2 == 64 and bm_in == 64 and bn_t == 128 and nsg_t == 8 and (s2_direct or ot_rows_t <= 24 or (ot_rows_t == 32 and ot_f16)) and @rem(cur_out_w, bn_t * nrep_cand) == 0)
            nrep_cand
        else
            1;
        const compact_smem_env = parseEnvInt("TNX_MOE_S2_COMPACT_SMEM", 0) != 0;
        const kg2_overlap_env = parseEnvInt("TNX_MOE_S2_KG2_OVERLAP", 0) != 0;
        const compact_smem = compact_smem_env and !persist_s2 and (s2_pair == 1) and !s2_direct and (n_rep == 1) and !ot_f16 and (ot_rows_t == 32) and (bn_t == 128) and (bm_s2 == 64) and (nsg_t == 8) and !use_slot_scatter;
        const kg2_overlap = kg2_overlap_env and (@divExact(inter, 256) == 2);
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
            .compact_smem = compact_smem,
            .kg2_overlap = kg2_overlap,
        };
        if (det_i32_mode) {
            const no_ovf_zero = (det_mode_u8 == 5) and det5NoOvfZeroEnabled();
            const det_kern = if (no_ovf_zero) try getStage2DetI32Det5InplaceKernel() else kern;
            const det_key = Stage2DetI32CfgKey{ .base = key, .det_mode = det_mode_u8, .inplace_acc = if (no_ovf_zero) 1 else 0 };
            _ = std.c.pthread_mutex_lock(&g_fused_mu);
            const kcfg = g_stage2_det_i32_cfgs.get(det_key) orelse blk_d32: {
                const c = mlx.mlx_fast_metal_kernel_config_new();
                errdefer {
                    _ = mlx.mlx_fast_metal_kernel_config_free(c);
                    _ = std.c.pthread_mutex_unlock(&g_fused_mu);
                }
                if (no_ovf_zero) {
                    try addDetI32OvfOnlyOutputs(c);
                } else {
                    try addDetI32Outputs(c, m_rows, k_dim, det_mode_u8);
                }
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
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COMPACT_SMEM_T", @intFromBool(compact_smem)));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KG2_OVERLAP_T", @intFromBool(kg2_overlap)));
                try g_stage2_det_i32_cfgs.put(std.heap.c_allocator, det_key, c);
                break :blk_d32 c;
            };
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            if (no_ovf_zero) {
                const dz = try det5InitZero(tcount_s2, m_rows, k_dim, st);
                const y_acc = dz.y_acc;
                var y_acc_owned = true;
                defer if (y_acc_owned) {
                    _ = mlx.mlx_array_free(y_acc);
                };
                defer _ = mlx.mlx_array_free(dz.ovf_cnt);

                const ins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles_s2, tcount_s2, order, scores, y_acc, dz.ovf_cnt };
                const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
                defer _ = mlx.mlx_vector_array_free(in_vec);
                var out_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(out_vec);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, det_kern, in_vec, kcfg, st));

                var ovf_idx = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ovf_idx);
                var ovf_val = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ovf_val);
                try mlx.check(mlx.mlx_vector_array_get(&ovf_idx, out_vec, 0));
                try mlx.check(mlx.mlx_vector_array_get(&ovf_val, out_vec, 1));
                const tbl = try buildDet5Table(ovf_idx, ovf_val, dz.ovf_cnt, st);
                if (opts.det5_defer_out) |d_out| {
                    d_out.* = .{
                        .y_acc = y_acc,
                        .ht_key = tbl.ht_key,
                        .ht_val = tbl.ht_val,
                        .ovf_bloom = tbl.ovf_bloom,
                        .ht_stat = tbl.ht_stat,
                    };
                    y_acc_owned = false;
                    return .{ .ctx = null };
                }
                defer _ = mlx.mlx_array_free(tbl.ht_key);
                defer _ = mlx.mlx_array_free(tbl.ht_val);
                defer _ = mlx.mlx_array_free(tbl.ovf_bloom);
                defer _ = mlx.mlx_array_free(tbl.ht_stat);
                return try finalizeDetI32Det5Prepared(y_acc, tbl.ht_key, tbl.ht_val, tbl.ovf_bloom, tbl.ht_stat, shared_down_opt, gate_opt, m_rows, k_dim, out_dt, st);
            }
            const ins = [_]mlx.mlx_array{ act_q, w_dn, act_s, ws_dn, tiles_s2, tcount_s2, order, scores };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            var out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, det_kern, in_vec, kcfg, st));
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
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COMPACT_SMEM_T", @intFromBool(compact_smem)));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KG2_OVERLAP_T", @intFromBool(kg2_overlap)));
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
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COMPACT_SMEM_T", @intFromBool(compact_smem)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KG2_OVERLAP_T", @intFromBool(kg2_overlap)));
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

/// Persistent accumulator state for expert-striped Stage-2 `MODE 2` (`DET_I32=5`).
pub const StripedStage2State = struct {
    y_acc: mlx.mlx_array = .{ .ctx = null },
    ovf_idx: mlx.mlx_array = .{ .ctx = null },
    ovf_val: mlx.mlx_array = .{ .ctx = null },
    ovf_cnt: mlx.mlx_array = .{ .ctx = null },
    sync: mlx.mlx_array = .{ .ctx = null },

    pub fn deinit(self: *StripedStage2State) void {
        if (self.y_acc.ctx != null) _ = mlx.mlx_array_free(self.y_acc);
        if (self.ovf_idx.ctx != null) _ = mlx.mlx_array_free(self.ovf_idx);
        if (self.ovf_val.ctx != null) _ = mlx.mlx_array_free(self.ovf_val);
        if (self.ovf_cnt.ctx != null) _ = mlx.mlx_array_free(self.ovf_cnt);
        if (self.sync.ctx != null) _ = mlx.mlx_array_free(self.sync);
        self.* = .{};
    }
};

/// Allocates and zeroes `Y_ACC [m_rows, k_dim]` + `OVF_CNT [8]`, and allocates uninitialized
/// `OVF_IDX`/`OVF_VAL` once before the Stage-2 expert-strip loop.
pub fn stripedStage2Init(
    tcount: mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    st: mlx.mlx_stream,
) !StripedStage2State {
    if (m_rows < 1 or k_dim < 4 or @rem(k_dim, 4) != 0) return error.TurboNaxBadShape;
    if (@as(i64, m_rows) * @as(i64, k_dim) > 0x7FFFFFFE) return error.TurboNaxBadShape;
    const dz = try det5InitZero(tcount, m_rows, k_dim, st);
    errdefer {
        _ = mlx.mlx_array_free(dz.y_acc);
        _ = mlx.mlx_array_free(dz.ovf_cnt);
    }
    const ovf = try det5AllocOvf(tcount, st);
    errdefer {
        _ = mlx.mlx_array_free(ovf.ovf_idx);
        _ = mlx.mlx_array_free(ovf.ovf_val);
    }
    var sync = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync);
    try mlx.check(mlx.mlx_array_set(&sync, tcount));
    return .{
        .y_acc = dz.y_acc,
        .ovf_idx = ovf.ovf_idx,
        .ovf_val = ovf.ovf_val,
        .ovf_cnt = dz.ovf_cnt,
        .sync = sync,
    };
}

/// Runs `MODE 2` (`DET_I32=5`, `INPLACE_ACC=2`, `E_RANGE_T=1`) for expert slice `[e_lo, e_hi)`
/// with `w_dn_slice [e_hi - e_lo, k_dim, inter]`, accumulating deterministically into `state`.
pub fn stripedStage2Step(
    state: *StripedStage2State,
    act_q: mlx.mlx_array,
    w_dn_slice: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    expert_off: mlx.mlx_array,
    e_lo: c_int,
    e_hi: c_int,
    n_strips: c_int,
    total_pairs: c_int,
    max_tiles: c_int,
    k_dim: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    bm_tile: c_int,
    st: mlx.mlx_stream,
) !void {
    if (e_lo < 0 or e_hi <= e_lo or n_strips < 1 or total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or topk > 15 or m_rows * topk != total_pairs or k_dim < 4 or @rem(k_dim, 4) != 0 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (bm_tile != 32 and bm_tile != 64 and bm_tile != 128) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const kern = try getStage2DetI32Det5StripedKernel();
    const s2_bm_env = parseEnvInt("TNX_MOE_S2_BM", -1);
    const s2_bm_min_pairs = parseEnvInt("TNX_MOE_S2_BM_MIN_PAIRS", 0);
    const s2_direct = s2DirectScatterEnabled();
    const bm_s2: c_int = if (s2_bm_env == 32)
        32
    else if (s2_bm_env == 64 and bm_tile >= 64)
        (if (s2_bm_min_pairs > 0 and total_pairs < s2_bm_min_pairs) 32 else 64)
    else
        bm_tile;
    const s2_bn_raw = parseEnvInt("TNX_MOE_S2_BN", 128);
    const bn_t: c_int = if (s2_bn_raw == 64) 64 else if (s2_bn_raw == 256 and bm_s2 == 64) 256 else 128;
    const nsg_s2_raw = parseEnvInt("TNX_MOE_S2_NSG", if ((bm_s2 == 128 and bn_t == 128) or bn_t == 256) 16 else 8);
    const nsg_t: c_int = if ((bm_s2 == 128 and bn_t == 128) or bn_t == 256) 16 else if (nsg_s2_raw == 16 and bn_t == 128 and bm_s2 >= 64) 16 else if (nsg_s2_raw == 4 and (bn_t == 64 or (bm_s2 <= 64 and bn_t == 128))) 4 else 8;
    const ot_default: c_int = if (bn_t == 64 or bn_t == 128) 16 else 8;
    const ot_raw = parseEnvInt("TNX_MOE_S2_OT_ROWS", ot_default);
    const ot_rows_t: c_int = if (ot_raw == 64 and bm_s2 == 64 and (bn_t == 64 or bn_t == 128))
        64
    else if ((ot_raw == 32 or (ot_raw == 64 and bm_s2 == 32)) and (bn_t == 64 or bn_t == 128))
        32
    else if (ot_raw == 24 and (bn_t == 64 or bn_t == 128) and (nsg_t == 4 or nsg_t == 8))
        24
    else if ((ot_raw == 16 or (ot_raw == 64 and bm_s2 == 128)) and (nsg_t == 16 or bn_t == 64 or bn_t == 128))
        16
    else
        8;
    const ot_f16_raw = parseEnvInt("TNX_MOE_S2_OT_F16", 0);
    if (ot_f16_raw != 0 and ot_f16_raw != 1) return error.TurboNaxSlotScatterRefused;
    if (!s2_direct and ot_f16_raw == 0 and ot_rows_t == 64 and bn_t == 128) return error.TurboNaxSlotScatterRefused;
    const ot_f16: bool = !s2_direct and (ot_f16_raw == 1);
    const tile_x = parseEnvInt("TNX_MOE_S2_TILEX", 0) != 0;
    const nrep_raw = parseEnvInt("TNX_MOE_S2_NREP", 1);
    const nrep_cand: c_int = if (nrep_raw == 4) 4 else if (nrep_raw == 2) 2 else 1;
    const n_rep: c_int = if (tile_x and bm_s2 == 64 and bm_tile == 64 and bn_t == 128 and nsg_t == 8 and (s2_direct or ot_rows_t <= 24 or (ot_rows_t == 32 and ot_f16)) and @rem(k_dim, bn_t * nrep_cand) == 0)
        nrep_cand
    else
        1;
    const sub_n: c_int = @divExact(bm_tile, bm_s2);
    const full_grid: c_int = max_tiles * sub_n;
    const tile_grid_s2: c_int = @min(full_grid, @max(@as(c_int, 80), @divTrunc(full_grid + n_strips - 1, n_strips) * 2));

    const key = Stage2ScatterH8CfgKey{
        .m_rows = m_rows,
        .max_tiles = max_tiles,
        .k_dim = k_dim,
        .inter = inter,
        .topk = topk,
        .sc_dt = sc_dt,
        .ord_dt = ord_dt,
        .bm_t = bm_s2,
        .bm_in = bm_tile,
        .bn_t = bn_t,
        .nsg_t = nsg_t,
        .ot_rows_t = ot_rows_t,
        .ot_f16 = ot_f16,
        .tile_x = tile_x,
        .expert_persist = false,
        .coalesce_tiles = false,
        .tile_pair = 1,
        .grid_exp = 0,
        .direct_scatter = s2_direct,
        .n_rep = n_rep,
    };
    const det_key = Stage2DetI32CfgKey{
        .base = key,
        .det_mode = 5,
        .inplace_acc = 2,
        .e_range = true,
        .tile_grid_override = tile_grid_s2,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_stage2_det_i32_cfgs.get(det_key) orelse blk_s2d: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const sync_sh = [_]c_int{8};
        const n_blocks = @divTrunc(k_dim + bn_t - 1, bn_t);
        const nt_s2: c_int = nsg_t * 32;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sync_sh, 1, .uint32));
        if (tile_x) {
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
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BM_IN", bm_tile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BN_T", bn_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSG_T", nsg_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_ROWS_T", ot_rows_t));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_F16_T", @intFromBool(ot_f16)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_X", @intFromBool(tile_x)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERT_PERSIST", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COALESCE_TILES", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILE_PAIR_T", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIRECT_SCATTER_T", @intFromBool(s2_direct)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N_REP_T", n_rep));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "COMPACT_SMEM_T", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "KG2_OVERLAP_T", 0));
        try g_stage2_det_i32_cfgs.put(std.heap.c_allocator, det_key, c);
        break :blk_s2d c;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const e_range_vals = [_]u32{ @intCast(e_lo), @intCast(e_hi), @intCast(tile_grid_s2), 0, 0, 0, 0, 0 };
    const e_range_arr = mlx.mlx_array_new_data(&e_range_vals, &[_]c_int{8}, 1, .uint32);
    defer _ = mlx.mlx_array_free(e_range_arr);

    const ins = [_]mlx.mlx_array{
        act_q,
        w_dn_slice,
        act_s,
        ws_dn,
        tiles,
        tcount,
        order,
        scores,
        expert_off,
        e_range_arr,
        state.y_acc,
        state.ovf_idx,
        state.ovf_val,
        state.ovf_cnt,
        state.sync,
    };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var next_sync = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next_sync);
    try mlx.check(mlx.mlx_vector_array_get(&next_sync, out_vec, 0));
    _ = mlx.mlx_array_free(state.sync);
    state.sync = next_sync;
}

/// Builds the `DET_I32=5` overflow hash table after all Stage-2 strips complete and transfers `y_acc`
/// into `Det5Deferred` for deferred `HC_MODE=15` finalization.
pub fn stripedStage2FinishDet5(
    state: *StripedStage2State,
    st: mlx.mlx_stream,
) !Det5Deferred {
    defer state.deinit();
    const tbl = try buildDet5TableImpl(state.ovf_idx, state.ovf_val, state.ovf_cnt, state.sync, st);
    const y_acc = state.y_acc;
    state.y_acc = .{ .ctx = null };
    return .{
        .y_acc = y_acc,
        .ht_key = tbl.ht_key,
        .ht_val = tbl.ht_val,
        .ovf_bloom = tbl.ovf_bloom,
        .ht_stat = tbl.ht_stat,
    };
}

/// Builds the `DET_I32=5` overflow hash table and runs `MODE 45` finalization (with optional shared-expert add).
pub fn stripedStage2Finish(
    state: *StripedStage2State,
    shared_down_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_dim: c_int,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !mlx.mlx_array {
    var d5 = try stripedStage2FinishDet5(state, st);
    defer d5.deinit();
    return finalizeDetI32Det5Prepared(
        d5.y_acc,
        d5.ht_key,
        d5.ht_val,
        d5.ovf_bloom,
        d5.ht_stat,
        shared_down_opt,
        gate_opt,
        m_rows,
        k_dim,
        out_dt,
        st,
    );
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

    const nsg: c_int = if (k_dim <= 2048 and e_cnt < 128) 16 else 8;
    const x_pad: i64 = (k_dim + 7) & ~@as(i64, 7);
    const red_cols: i64 = @min(@as(i64, e_cnt), 256);
    const smem_bytes: i64 = x_pad * 2 + @as(i64, e_cnt) * 4 + @as(i64, nsg) * red_cols * 4 + @as(i64, nsg) * 4 + @as(i64, topk) * 4;
    if (smem_bytes > 32768) return error.TurboNaxBadShape;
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

pub const RotRouterTopKGateOut = struct {
    x_rot: mlx.mlx_array, // [M, K] rot_dt
    inds: mlx.mlx_array, // [M, topk] uint32
    scores: mlx.mlx_array, // [M, topk] out_dt
    s_gate: mlx.mlx_array, // [M] out_dt

    pub fn deinit(self: *RotRouterTopKGateOut) void {
        if (self.x_rot.ctx != null) _ = mlx.mlx_array_free(self.x_rot);
        if (self.inds.ctx != null) _ = mlx.mlx_array_free(self.inds);
        if (self.scores.ctx != null) _ = mlx.mlx_array_free(self.scores);
        if (self.s_gate.ctx != null) _ = mlx.mlx_array_free(self.s_gate);
        self.* = .{
            .x_rot = .{ .ctx = null },
            .inds = .{ .ctx = null },
            .scores = .{ .ctx = null },
            .s_gate = .{ .ctx = null },
        };
    }
};

/// Single-dispatch fused MoE decode prologue (`M <= 16, E <= 256, E % 16 == 0, K <= 4096, K % 256 == 0`):
/// RotateBlock(`x`) -> `x_rot` + router GEMV (`X @ W_R`) + softmax + deterministic top-K + renorm +
/// `shared_expert_gate` dot (`X @ W_SG`).
pub fn moeRotRouterTopKGate(
    x: mlx.mlx_array, // [M, K] bf16
    w_r: mlx.mlx_array, // [K, E] bf16 (pre-transposed)
    w_sg: mlx.mlx_array, // [K, 1] or [K] bf16 (pre-transposed)
    topk: c_int,
    rot_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    st: mlx.mlx_stream,
) !RotRouterTopKGateOut {
    const xsh = mlx.getShape(x);
    const rsh = mlx.getShape(w_r);
    const sgh = mlx.getShape(w_sg);
    if (xsh.len != 2 or rsh.len != 2) return error.TurboNaxBadShape;
    const m_rows = xsh[0];
    const k_dim = xsh[1];
    const e_cnt = rsh[1];
    const sg_ok = (sgh.len == 2 and sgh[0] == k_dim and sgh[1] == 1) or (sgh.len == 1 and sgh[0] == k_dim);
    if (!sg_ok or rsh[0] != k_dim) return error.TurboNaxBadShape;
    if (m_rows < 1 or m_rows > 16 or k_dim < 256 or k_dim > 4096 or @rem(k_dim, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (e_cnt < 16 or e_cnt > 256 or @rem(e_cnt, 16) != 0 or topk < 1 or topk > 32 or topk > e_cnt) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_r) != .bfloat16 or mlx.mlx_array_dtype(w_sg) != .bfloat16) {
        return error.TurboNaxBadShape;
    }
    if (rot_dt != .bfloat16 and rot_dt != .float32) return error.TurboNaxBadShape;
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

    const kern = try getRotRouterTopKGateKernel();
    const key = RotRouterTopKGateCfgKey{
        .m_rows = m_rows,
        .k_dim = k_dim,
        .e_cnt = e_cnt,
        .topk = topk,
        .rot_dt = rot_dt,
        .out_dt = out_dt,
    };
    _ = std.c.pthread_mutex_lock(&g_fused_mu);
    const kcfg = g_rot_router_topk_gate_cfgs.get(key) orelse blk_cfg: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        }
        const xr_sh = [_]c_int{ m_rows, k_dim };
        const pair_sh = [_]c_int{ m_rows, topk };
        const sg_sh = [_]c_int{m_rows};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &xr_sh, 2, rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sg_sh, 1, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_rows * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "XT", rot_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", out_dt));
        try g_rot_router_topk_gate_cfgs.put(std.heap.c_allocator, key, cfg);
        break :blk_cfg cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_fused_mu);

    const ins = [_]mlx.mlx_array{ x_c, wr_c, wsg_c };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, st));

    var out: RotRouterTopKGateOut = .{
        .x_rot = mlx.mlx_array_new(),
        .inds = mlx.mlx_array_new(),
        .scores = mlx.mlx_array_new(),
        .s_gate = mlx.mlx_array_new(),
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.x_rot, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.inds, out_vec, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.scores, out_vec, 2));
    try mlx.check(mlx.mlx_vector_array_get(&out.s_gate, out_vec, 3));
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
    return moeRouterTopKGatePrefillI8Scoped(xq, xs, wr_q, wr_s, wsg_rot, topk, out_dt, true, st);
}

/// Same as `moeRouterTopKGatePrefillI8`, with `allow_splitn` scoping whether `TNX_ROUTER_NAX_SPLITN`
/// and `TNX_ROUTER_NAX_SPLITK` may activate the 2-launch split-N / split-K router path.
pub fn moeRouterTopKGatePrefillI8Scoped(
    xq: mlx.mlx_array, // [M, K] int8
    xs: mlx.mlx_array, // [K/256, M] float32
    wr_q: mlx.mlx_array, // [E, K] int8
    wr_s: mlx.mlx_array, // [K/256, E] float32
    wsg_rot: mlx.mlx_array, // [K] float32
    topk: c_int,
    out_dt: mlx.mlx_dtype,
    allow_splitn: bool,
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

    const splitn_mode = if (allow_splitn) parseEnvInt("TNX_ROUTER_NAX_SPLITN", 0) else 0;
    const splitk_mode = if (allow_splitn) parseEnvInt("TNX_ROUTER_NAX_SPLITK", 0) else 0;
    const raw_sk_sn: c_int = if (splitk_mode == 2 or splitk_mode == 4 or splitk_mode == 8) splitk_mode else 1;
    const sk_sn: c_int = if (m_rows > 256) 1 else raw_sk_sn;
    const use_splitn_router = ((splitn_mode == 1 or splitn_mode == 2) and m_rows >= 16 and m_rows <= 1024) or
        (raw_sk_sn > 1 and m_rows >= 16 and m_rows <= 256);
    if (use_splitn_router and e_cnt == 256 and k_dim == 2048 and @rem(nb_k, sk_sn) == 0) {
        const bm_sn: c_int = 32;
        const bn_sn: c_int = if (m_rows > 256) 32 else if (splitn_mode == 1) 64 else 32;
        const nsg_sn: c_int = 4;

        // Launch 1: FUSED_MOE_MODE == 51 (NAX INT8 GEMM split across N and optionally K -> L2-resident LOGITS f32)
        const kern_sn1 = try getRouterTopKGateSplitNGemmKernel();
        const key_sn1 = RouterTopKGateSplitNGemmCfgKey{
            .m_rows = m_rows,
            .k_dim = k_dim,
            .e_cnt = e_cnt,
            .bm_t = bm_sn,
            .bn_t = bn_sn,
            .nsg_t = nsg_sn,
            .sk_t = sk_sn,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const kcfg_sn1 = g_router_topk_gate_splitn_gemm_cfgs.get(key_sn1) orelse blk_cfg_sn1: {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const nt_sn: c_int = nsg_sn * 32;
            const n_tiles: c_int = @divTrunc(e_cnt + bn_sn - 1, bn_sn);
            const m_tiles: c_int = @divTrunc(m_rows + bm_sn - 1, bm_sn);
            if (sk_sn > 1) {
                const logits_sh3 = [_]c_int{ sk_sn, m_rows, e_cnt };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &logits_sh3, 3, .float32));
            } else {
                const logits_sh2 = [_]c_int{ m_rows, e_cnt };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &logits_sh2, 2, .float32));
            }
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tiles * nt_sn, m_tiles, sk_sn));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt_sn, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_T", bm_sn));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN_T", bn_sn));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG_T", nsg_sn));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLIT_K", sk_sn));
            try g_router_topk_gate_splitn_gemm_cfgs.put(std.heap.c_allocator, key_sn1, cfg);
            break :blk_cfg_sn1 cfg;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const ins_sn1 = [_]mlx.mlx_array{ xq_c, xs_c, wrq_c, wrs_c };
        const in_vec_sn1 = mlx.mlx_vector_array_new_data(&ins_sn1, ins_sn1.len);
        defer _ = mlx.mlx_vector_array_free(in_vec_sn1);
        var out_vec_sn1 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec_sn1);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec_sn1, kern_sn1, in_vec_sn1, kcfg_sn1, st));

        var logits_sn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_sn);
        try mlx.check(mlx.mlx_vector_array_get(&logits_sn, out_vec_sn1, 0));

        // Launch 2: FUSED_MOE_MODE == 52 (M-TG 1-SG/token optional fixed-order SPLIT_K fold + softmax + top-K + renorm + SG_LOGIT)
        const kern_sn2 = try getRouterTopKGateSplitNSoftmaxKernel();
        const key_sn2 = RouterTopKGateSplitNSoftmaxCfgKey{
            .m_rows = m_rows,
            .k_dim = k_dim,
            .e_cnt = e_cnt,
            .topk = topk,
            .sk_t = sk_sn,
            .out_dt = out_dt,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const kcfg_sn2 = g_router_topk_gate_splitn_softmax_cfgs.get(key_sn2) orelse blk_cfg_sn2: {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const pair_sh = [_]c_int{m_rows * topk};
            const sc_sh = [_]c_int{ m_rows, topk };
            const sg_sh = [_]c_int{m_rows};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sc_sh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sg_sh, 1, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_rows * 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SPLIT_K", sk_sn));
            try g_router_topk_gate_splitn_softmax_cfgs.put(std.heap.c_allocator, key_sn2, cfg);
            break :blk_cfg_sn2 cfg;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const ins_sn2 = [_]mlx.mlx_array{ logits_sn, xq_c, xs_c, wsg_c };
        const in_vec_sn2 = mlx.mlx_vector_array_new_data(&ins_sn2, ins_sn2.len);
        defer _ = mlx.mlx_vector_array_free(in_vec_sn2);
        var out_vec_sn2 = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec_sn2);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec_sn2, kern_sn2, in_vec_sn2, kcfg_sn2, st));

        var out_sn: RouterTopKGateOut = .{
            .inds_u32 = mlx.mlx_array_new(),
            .scores = mlx.mlx_array_new(),
            .sg_logit = mlx.mlx_array_new(),
        };
        errdefer out_sn.deinit();
        try mlx.check(mlx.mlx_vector_array_get(&out_sn.inds_u32, out_vec_sn2, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out_sn.scores, out_vec_sn2, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out_sn.sg_logit, out_vec_sn2, 2));
        return out_sn;
    }

    const use_smallm_1tg = (parseEnvInt("TNX_ROUTER_SMALLM_1TG", 0) != 0) and
        m_rows >= 16 and m_rows <= 128 and e_cnt == 256 and k_dim == 2048;
    if (use_smallm_1tg) {
        const kern_1tg = try getRouterTopKGateSmallM1tgKernel();
        const key_1tg = RouterTopKGateSmallM1tgCfgKey{
            .m_rows = m_rows,
            .k_dim = k_dim,
            .e_cnt = e_cnt,
            .topk = topk,
            .out_dt = out_dt,
        };
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        const kcfg_1tg = g_router_topk_gate_smallm_1tg_cfgs.get(key_1tg) orelse blk_cfg_1tg: {
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                _ = std.c.pthread_mutex_unlock(&g_fused_mu);
            }
            const pair_sh = [_]c_int{m_rows * topk};
            const sc_sh = [_]c_int{ m_rows, topk };
            const sg_sh = [_]c_int{m_rows};
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pair_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sc_sh, 2, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sg_sh, 1, out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_rows * 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "TOUT", out_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e_cnt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NK", topk));
            try g_router_topk_gate_smallm_1tg_cfgs.put(std.heap.c_allocator, key_1tg, cfg);
            break :blk_cfg_1tg cfg;
        };
        _ = std.c.pthread_mutex_unlock(&g_fused_mu);

        const ins_1tg = [_]mlx.mlx_array{ xq_c, xs_c, wrq_c, wrs_c, wsg_c };
        const in_vec_1tg = mlx.mlx_vector_array_new_data(&ins_1tg, ins_1tg.len);
        defer _ = mlx.mlx_vector_array_free(in_vec_1tg);
        var out_vec_1tg = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec_1tg);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec_1tg, kern_1tg, in_vec_1tg, kcfg_1tg, st));

        var out_1tg: RouterTopKGateOut = .{
            .inds_u32 = mlx.mlx_array_new(),
            .scores = mlx.mlx_array_new(),
            .sg_logit = mlx.mlx_array_new(),
        };
        errdefer out_1tg.deinit();
        try mlx.check(mlx.mlx_vector_array_get(&out_1tg.inds_u32, out_vec_1tg, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out_1tg.scores, out_vec_1tg, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out_1tg.sg_logit, out_vec_1tg, 2));
        return out_1tg;
    }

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
    const rq_fast_pre = moeRqFastLevel() != 0;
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

    const w_gu_h: ?mlx.mlx_array = if (want_split)
        try zeroArray(&[_]c_int{ 1, 2 * inter, k_dim }, .int8, st)
    else
        null;
    defer if (w_gu_h) |wh| {
        _ = mlx.mlx_array_free(wh);
    };
    var qa_m25_spw: ?QuantI8 = if (w_gu_h) |wh|
        try coopGemmStage1SwigluQuantB256BmOpts(
            xq,
            wh,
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
            .{ .split_override = true, .pre_override = true, .w_hi = wh, .e_half = 1 },
            st,
        )
    else
        null;
    defer if (qa_m25_spw) |*q25s| q25s.deinit();
    var qa_spw: ?QuantI8 = if (w_gu_h) |wh|
        try coopGemmStage1SwigluQuantB256SplitW(
            xq,
            wh,
            wh,
            xs,
            ws_gu,
            1,
            rt_small.tiles,
            rt_small.count,
            rt_small.rmap,
            pairs_small,
            rt_small.max_tiles,
            inter,
            k_dim,
            true,
            st,
        )
    else
        null;
    defer if (qa_spw) |*qs| qs.deinit();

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

    const det_i32_pre = stage2DetMode();
    const pre_pair: c_int = resolvePairFlag(parseEnvInt("TNX_MOE_S2_PAIR", -1));
    var y_s2_bm64_sh: mlx.mlx_array = .{ .ctx = null };
    defer if (y_s2_bm64_sh.ctx != null) {
        _ = mlx.mlx_array_free(y_s2_bm64_sh);
    };
    if (stage2DetTopKLimit(det_i32_pre) != 0) {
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

    var ev_buf: [32]mlx.mlx_array = undefined;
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
    if (qa_m25_spw) |q25s| {
        if (q25s.q.ctx != null) {
            ev_buf[ev_n] = q25s.q;
            ev_buf[ev_n + 1] = q25s.s;
            ev_n += 2;
        }
    }
    if (qa_spw) |qs| {
        if (qs.q.ctx != null) {
            ev_buf[ev_n] = qs.q;
            ev_buf[ev_n + 1] = qs.s;
            ev_n += 2;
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
        if (!std.math.isFinite(a_s) or !std.math.isFinite(b_s) or @abs(a_s - b_s) > 1e-6 * @max(@abs(b_s), 1.0)) swq_s_bad += 1;
    }
    var fused_s_bad: usize = 0;
    for (st1_fs, st1_rs) |a_s, b_s| {
        if (!std.math.isFinite(a_s) or !std.math.isFinite(b_s) or @abs(a_s - b_s) > 1e-3 * @max(@abs(b_s), 1.0)) fused_s_bad += 1;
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
    var nonfinite: [3]usize = @splat(0); // Fused, SWQ scatter, independent reference.
    var first_nonfinite: [3]usize = @splat(n_out);
    for (0..n_out) |idx| {
        fused_v[idx] = arrays.outAt(y_fused, out_dt, idx);
        swq_v[idx] = arrays.outAt(y_swq_sc, out_dt, idx);
        ref_v[idx] = arrays.outAt(y_ref, out_dt, idx);
        for ([_]f64{ fused_v[idx], swq_v[idx], ref_v[idx] }, 0..) |value, side| {
            if (!std.math.isFinite(value)) {
                nonfinite[side] += 1;
                if (first_nonfinite[side] == n_out) first_nonfinite[side] = idx;
            }
        }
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
    const pass = nonfinite[0] == 0 and nonfinite[1] == 0 and nonfinite[2] == 0 and std.math.isFinite(fused_l2) and std.math.isFinite(swq_l2) and std.math.isFinite(fused_cos) and fused_l2 <= lim and swq_l2 <= lim and fused_cos >= 0.99999 and swq_q_bad == 0 and swq_s_bad == 0 and fused_q_bad == 0 and fused_s_bad == 0;
    if (!pass) {
        std.debug.print(
            "hint8_moe_fused prefill M={d} BM={d} K={d} inter={d} out={d}: fused_l2={e:.3} cos={d:.6} swq_l2={e:.3} swq_bad=({d},{d}) fused_bad=({d},{d}) -> FAIL\n",
            .{ m_rows, bm_tile, k_dim, inter, @backingInt(out_dt), fused_l2, fused_cos, swq_l2, swq_q_bad, swq_s_bad, fused_q_bad, fused_s_bad },
        );
        std.debug.print("  DET_I32={d} topk={d} max_overflow_records={d} nonfinite(fused,swq,ref)=({d},{d},{d})\n", .{ stage2DetMode(), topk, total_pairs * k_dim, nonfinite[0], nonfinite[1], nonfinite[2] });
        for ([_][]const f64{ fused_v, swq_v, ref_v }, [_][]const u8{ "fused", "swq", "ref" }, 0..) |values, label, side| {
            const idx = first_nonfinite[side];
            if (idx < n_out) std.debug.print("  {s}: first_nonfinite row={d} col={d} value={d}\n", .{ label, idx / k_dim, idx % k_dim, values[idx] });
        }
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

/// The kit's router with equal logits given to the highest expert index, as in stock MLX and in this file's
/// routers. The kit gives them to the lowest, so it runs on the reversed experts.
pub fn stockRouterRef(st: mlx.mlx_stream, logits: mlx.mlx_array, topk: c_int, out_dt: mlx.mlx_dtype) !sdk.blocks.moe.routing.MoeRouting {
    const shape = mlx.getShape(logits);
    const last = shape[shape.len - 1] - 1;
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_arange(&order, @floatFromInt(last), -1.0, -1.0, .int32, st));
    var flipped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flipped);
    try mlx.check(mlx.mlx_take_axis(&flipped, logits, order, -1, st));
    var out = (try sdk.blocks.moe.router_kernel.moeRouterTopK(st, flipped, .{ .ctx = null }, topk, .softmax, true, 1.0, out_dt, 0, 0, null)) orelse return error.FusedRouterDeclined;
    var inds = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inds);
    try mlx.check(mlx.mlx_take(&inds, order, out.inds, st));
    _ = mlx.mlx_array_free(out.inds);
    out.inds = inds;
    return out;
}

/// Gives the experts of a router `[K, E]` equal weights in threes (`e`, `e + E/3`, `e + 2 (E/3)`), so that their
/// logits are equal and a top 4 or top 8 cuts through equal ones.
pub fn tieExperts(w_r: *mlx.mlx_array, st: mlx.mlx_stream) !void {
    const e_cnt = mlx.getShape(w_r.*)[1];
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_arange(&idx, 0, @floatFromInt(e_cnt), 1, .int32, st));
    const period = mlx.mlx_array_new_int(@divTrunc(e_cnt, 3));
    defer _ = mlx.mlx_array_free(period);
    var from = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(from);
    try mlx.check(mlx.mlx_remainder(&from, idx, period, st));
    var tied = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tied);
    try mlx.check(mlx.mlx_take_axis(&tied, w_r.*, from, 1, st));
    _ = mlx.mlx_array_free(w_r.*);
    w_r.* = tied;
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
        try tieExperts(&wr_bf, st);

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
        const rt_pf_ref = try stockRouterRef(st, rl_pf_ref, @intCast(topk), .bfloat16);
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
    try tieExperts(&wr_bf, st);
    var wsg_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_bf);
    try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f, .bfloat16, st));
    try evalSlice(&[_]mlx.mlx_array{ x_bf, wr_bf, wsg_bf });

    var fus = try moeRouterTopKGatePrefill(x_bf, wr_bf, wsg_bf, @intCast(topk), out_dt, st);
    defer fus.deinit();

    var rl_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rl_ref);
    try mlx.check(mlx.mlx_matmul(&rl_ref, x_bf, wr_bf, st));
    const rt_ref = try stockRouterRef(st, rl_ref, @intCast(topk), out_dt);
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
    try tieExperts(&wr_bf, st);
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
    const rt_ref = try stockRouterRef(st, rl_ref, @intCast(topk), out_dt);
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

fn orderedBf16(bits: u16) i32 {
    return if ((bits & 0x8000) != 0) @as(i32, 0x8000) - @as(i32, bits) else @as(i32, bits);
}

fn orderedF32(val: f32) i64 {
    const bits: u32 = @bitCast(val);
    return if ((bits & 0x8000_0000) != 0) @as(i64, 0x8000_0000) - @as(i64, bits) else @as(i64, bits);
}

fn checkRotRouterTopKGateParity(
    m_rows: usize,
    k_dim: usize,
    e_cnt: usize,
    topk: usize,
    rot_dt: mlx.mlx_dtype,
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
    try tieExperts(&wr_bf, st);
    var wsg_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_bf);
    try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f, .bfloat16, st));
    try evalSlice(&[_]mlx.mlx_array{ x_bf, wr_bf, wsg_bf });

    var fus = try moeRotRouterTopKGate(x_bf, wr_bf, wsg_bf, @intCast(topk), rot_dt, out_dt, st);
    defer fus.deinit();

    var ref_rrg = try moeRotRouterGate(x_bf, wr_bf, wsg_bf, rot_dt, st);
    defer ref_rrg.deinit();
    const rt_ref = try stockRouterRef(st, ref_rrg.r_logits, @intCast(topk), out_dt);
    defer _ = mlx.mlx_array_free(rt_ref.inds);
    defer _ = mlx.mlx_array_free(rt_ref.norm_scores);
    defer if (rt_ref.gate_logit.ctx != null) {
        _ = mlx.mlx_array_free(rt_ref.gate_logit);
    };

    var sg_f32_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sg_f32_ref);
    try mlx.check(mlx.mlx_matmul(&sg_f32_ref, x_f, wsg_f, st));

    try evalSlice(&[_]mlx.mlx_array{ fus.x_rot, fus.inds, fus.scores, fus.s_gate, ref_rrg.x_rot, ref_rrg.sg_logit, rt_ref.inds, rt_ref.norm_scores, sg_f32_ref });

    // 1. x_rot exactness (0-ULP / <= 1-ULP)
    const x_elems = m_rows * k_dim;
    var max_ulp: i64 = 0;
    if (rot_dt == .bfloat16) {
        const pg = mlx.mlx_array_data_bfloat16(fus.x_rot).?[0..x_elems];
        const pr = mlx.mlx_array_data_bfloat16(ref_rrg.x_rot).?[0..x_elems];
        for (0..x_elems) |idx| {
            const d: i64 = @intCast(@abs(orderedBf16(pg[idx]) - orderedBf16(pr[idx])));
            if (d > max_ulp) max_ulp = d;
        }
    } else {
        const pg = mlx.mlx_array_data_float32(fus.x_rot).?[0..x_elems];
        const pr = mlx.mlx_array_data_float32(ref_rrg.x_rot).?[0..x_elems];
        for (0..x_elems) |idx| {
            const d: i64 = @intCast(@abs(orderedF32(pg[idx]) - orderedF32(pr[idx])));
            if (d > max_ulp) max_ulp = d;
        }
    }
    if (max_ulp > 1) {
        std.debug.print("moeRotRouterTopKGate M={d} E={d} K={d} x_rot max_ulp={d} -> FAIL\n", .{ m_rows, e_cnt, k_dim, max_ulp });
        return false;
    }

    // 2. inds 100% exact
    var inds_g_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_g_i32);
    try mlx.check(mlx.mlx_astype(&inds_g_i32, fus.inds, .int32, st));
    var inds_r_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_r_i32);
    try mlx.check(mlx.mlx_astype(&inds_r_i32, rt_ref.inds, .int32, st));
    try evalSlice(&[_]mlx.mlx_array{ inds_g_i32, inds_r_i32 });
    const ig_ptr = mlx.mlx_array_data_int32(inds_g_i32).?;
    const ir_ptr = mlx.mlx_array_data_int32(inds_r_i32).?;
    for (0..m_rows * topk) |idx| {
        if (ig_ptr[idx] != ir_ptr[idx]) {
            std.debug.print("moeRotRouterTopKGate M={d} E={d} K={d} idx={d} mismatch: got={d} ref={d}\n", .{ m_rows, e_cnt, k_dim, idx, ig_ptr[idx], ir_ptr[idx] });
            return false;
        }
    }

    // 3. scores & s_gate accuracy
    var max_sc_err: f64 = 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..m_rows * topk) |idx| {
        const g = arrays.outAt(fus.scores, out_dt, idx);
        const r = arrays.outAt(rt_ref.norm_scores, out_dt, idx);
        const d = @abs(g - r);
        if (d > max_sc_err) max_sc_err = d;
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const cos_sc = dot / (@sqrt(na * nb) + 1e-30);

    var max_sg_err: f64 = 0.0;
    var sdot: f64 = 0.0;
    var sna: f64 = 0.0;
    var snb: f64 = 0.0;
    for (0..m_rows) |idx| {
        const g = arrays.outAt(fus.s_gate, out_dt, idx);
        const r_bf = arrays.outAt(ref_rrg.sg_logit, .bfloat16, idx);
        const r_cmp = if (out_dt == .float32) arrays.outAt(sg_f32_ref, .float32, idx) else r_bf;
        const d = @abs(g - r_cmp);
        if (d > max_sg_err) max_sg_err = d;
        sdot += g * r_bf;
        sna += g * g;
        snb += r_bf * r_bf;
    }
    const cos_sg = sdot / (@sqrt(sna * snb) + 1e-30);
    const sc_tol: f64 = if (out_dt == .float32) 1e-4 else 2e-3;
    if (!(max_sc_err <= sc_tol and max_sg_err <= 1e-4 and cos_sc >= 0.99999 and cos_sg >= 0.99999)) {
        std.debug.print(
            "moeRotRouterTopKGate M={d} E={d} K={d}: max_sc_err={e:.3} max_sg_err={e:.3} cos_sc={d:.7} cos_sg={d:.7} -> FAIL\n",
            .{ m_rows, e_cnt, k_dim, max_sc_err, max_sg_err, cos_sc, cos_sg },
        );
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
        ok = (try checkRotRouterTopKGateParity(m_rows, 2048, 256, 8, .bfloat16, .bfloat16, 0xFC40 + m_rows, st)) and ok;
        ok = (try checkRotRouterTopKGateParity(m_rows, 2048, 256, 8, .float32, .float32, 0xFC80 + m_rows, st)) and ok;
    }
    ok = (try checkRotRouterTopKGateParity(2, 4096, 256, 8, .bfloat16, .float32, 0xFCC1, st)) and ok;
    ok = (try checkRotRouterTopKGateParity(3, 1024, 48, 8, .bfloat16, .bfloat16, 0xFCC2, st)) and ok;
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

    // 2. S2_OT_ROWS=64 parity (BM=64, BN=128/64, NSG=8/4, TILEX=1, PAIR=1/0/2).
    // BN=128 requires explicit OT_F16=1 with deterministic accumulators.
    const S2OtArm = struct { bn: [*:0]const u8, nsg: [*:0]const u8, pair: [*:0]const u8, ot_f16: ?[*:0]const u8 };
    const s2_ot_arms = [_]S2OtArm{
        .{ .bn = "128", .nsg = "8", .pair = "1", .ot_f16 = "1" },
        .{ .bn = "128", .nsg = "8", .pair = "0", .ot_f16 = "1" },
        .{ .bn = "128", .nsg = "8", .pair = "2", .ot_f16 = "1" },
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
        const has_route = (route_hist_kernel != null) and (route_scan_kernel[0] != null) and (route_scatter_kernel != null);
        const has_s1 = (stage1_pre_kernel[0] != null) and (stage1_split_sw_kernel[0] != null) and (rot_quant256_kernel != null);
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
        const has_direct = stage1_split_sw_direct_kernel[0] != null;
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
        const has_df = stage1_direct_fused_kernel[0] != null;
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
        const has_df_pipe = stage1_direct_fused_pipe_kernel[0] != null;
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
    try tieExperts(&wr_ke_bf, st);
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
    const rt_ref = try stockRouterRef(st, rl_ref, @intCast(topk), out_dt);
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

    // Equal experts keep equal INT8 scores, so a picked expert needs its higher twin picked too.
    for (0..m_rows) |r| {
        const row = ig_ptr[r * topk ..][0..topk];
        for (row) |e| {
            const twin = e + @as(i32, @intCast(e_cnt / 3));
            if (twin < e_cnt and std.mem.indexOfScalar(i32, row, twin) == null) {
                std.debug.print("RouterPrefillI8 M={d} E={d} row={d}: picked {d} without its equal {d} -> FAIL\n", .{ m_rows, e_cnt, r, e, twin });
                return false;
            }
        }
    }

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
    {
        const sv = try SavedEnv.save("TNX_ROUTER_SMALLM_1TG");
        defer sv.restore();
        _ = setenv("TNX_ROUTER_SMALLM_1TG", "1", 1);
        for ([_]usize{ 16, 128 }) |m_rows| {
            ok = (try checkRouterTopKGatePrefillI8Case(m_rows, 2048, 256, 8, .bfloat16, "32", 0x75D0 + m_rows, st)) and ok;
        }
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

        for ([_][*:0]const u8{ "1", "2" }) |rq_str| {
            _ = setenv("TNX_MOE_RQ_FAST", rq_str, 1);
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
                std.debug.print("TNX_MOE_RQ_FAST={s} dt={s}: q_diff={d} s_diff={d} -> FAIL\n", .{ rq_str, sw_arm.name, q_diff, s_diff });
                ok = false;
            }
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
    _ = setenv("TNX_MOE_RQ_FAST", "2", 1);
    try prewarmPrefillPsos(st);
    {
        _ = std.c.pthread_mutex_lock(&g_fused_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_fused_mu);
        if (rot_quant256_fast2_kernel == null) {
            std.debug.print("TNX_MOE_RQ_FAST=2 prewarm FAIL\n", .{});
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

fn checkSplitWStage1Parity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const sv0 = try SavedEnv.save("TNX_MOE_S1_PREGATHER");
    defer sv0.restore();
    const sv1 = try SavedEnv.save("TNX_MOE_S1_FAST");
    defer sv1.restore();
    const sv2 = try SavedEnv.save("TNX_MOE_S1_RESIDENT");
    defer sv2.restore();
    const sv3 = try SavedEnv.save("TNX_MOE_S1_SPLIT");
    defer sv3.restore();
    const sv4 = try SavedEnv.save("TNX_MOE_S1_SPLIT_DIRECT");
    defer sv4.restore();
    const sv5 = try SavedEnv.save("TNX_MOE_S1_DIRECT_FUSED");
    defer sv5.restore();
    const sv6 = try SavedEnv.save("TNX_MOE_EXPERT_PERSIST");
    defer sv6.restore();

    const m_rows: usize = 32;
    const n_exp: usize = 16;
    const e_half: usize = 8;
    const k_dim: usize = 512;
    const inter: usize = 512;
    const topk: usize = 4;
    const total_pairs = m_rows * topk;
    const ig = inter / 256;

    var prng = std.Random.DefaultPrng.init(0x517cc1b727220a99);
    const rng = prng.random();
    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x1357, false);
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    for (inds_buf, 0..) |*ip, idx| {
        ip.* = @intCast((idx * 5 + rng.uintLessThan(usize, n_exp)) % n_exp);
    }

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0x2468);
    defer weights.deinit();

    var w_lo = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_lo);
    {
        var sl_lo = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl_lo);
        try mlx.check(mlx.mlx_slice(&sl_lo, weights.w_gu, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ @intCast(e_half), @intCast(2 * inter), @intCast(k_dim) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        try mlx.check(mlx.mlx_contiguous(&w_lo, sl_lo, false, st));
    }
    var w_hi = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_hi);
    {
        var sl_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl_hi);
        try mlx.check(mlx.mlx_slice(&sl_hi, weights.w_gu, &[_]c_int{ @intCast(e_half), 0, 0 }, 3, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        try mlx.check(mlx.mlx_contiguous(&w_hi, sl_hi, false, st));
    }

    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    {
        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
    }
    const root = @import("../root.zig");
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();

    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();
    try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, w_lo, w_hi, rt.tiles, rt.count, rt.rmap });

    const Arm = struct { name: []const u8, pre: [*:0]const u8, fast: [*:0]const u8, res: [*:0]const u8, split: [*:0]const u8, split_d: [*:0]const u8, df: [*:0]const u8 };
    const arms = [_]Arm{
        .{ .name = "mode1", .pre = "0", .fast = "0", .res = "0", .split = "0", .split_d = "0", .df = "0" },
        .{ .name = "mode20", .pre = "1", .fast = "0", .res = "0", .split = "0", .split_d = "0", .df = "0" },
        .{ .name = "mode25", .pre = "1", .fast = "0", .res = "0", .split = "1", .split_d = "0", .df = "0" },
        .{ .name = "mode30", .pre = "1", .fast = "1", .res = "0", .split = "0", .split_d = "0", .df = "0" },
        .{ .name = "mode31", .pre = "1", .fast = "0", .res = "1", .split = "0", .split_d = "0", .df = "0" },
        .{ .name = "mode36", .pre = "1", .fast = "0", .res = "0", .split = "1", .split_d = "1", .df = "0" },
        .{ .name = "mode37", .pre = "1", .fast = "0", .res = "0", .split = "0", .split_d = "0", .df = "1" },
    };

    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    var ok = true;
    for (arms) |arm| {
        _ = setenv("TNX_MOE_S1_PREGATHER", arm.pre, 1);
        _ = setenv("TNX_MOE_S1_FAST", arm.fast, 1);
        _ = setenv("TNX_MOE_S1_RESIDENT", arm.res, 1);
        _ = setenv("TNX_MOE_S1_SPLIT", arm.split, 1);
        _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", arm.split_d, 1);
        _ = setenv("TNX_MOE_S1_DIRECT_FUSED", arm.df, 1);

        var qa_ref = try coopGemmStage1SwigluQuantB256(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, st);
        defer qa_ref.deinit();
        var qa_spw = try coopGemmStage1SwigluQuantB256SplitW(xq.q, w_lo, w_hi, xq.s, weights.ws_gu, @intCast(e_half), rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, st);
        defer qa_spw.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s, qa_spw.q, qa_spw.s });

        const q_r = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
        defer alloc.free(q_r);
        const q_s = try readInt8AsI32(qa_spw.q, total_pairs * inter, st);
        defer alloc.free(q_s);
        const s_r = mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData;
        const s_s = mlx.mlx_array_data_float32(qa_spw.s) orelse return error.NoHostData;
        var q_diff: usize = 0;
        var s_diff: usize = 0;
        for (0..total_pairs * inter) |qi| {
            if (q_r[qi] != q_s[qi]) q_diff += 1;
        }
        for (0..ig * total_pairs) |si| {
            if (@as(u32, @bitCast(s_r[si])) != @as(u32, @bitCast(s_s[si]))) s_diff += 1;
        }
        if (q_diff != 0 or s_diff != 0) {
            std.debug.print("SplitW {s}: q_diff={d} s_diff={d} -> FAIL\n", .{ arm.name, q_diff, s_diff });
            ok = false;
        }
    }
    return ok;
}

test "gpu-nax: hint8_moe_fused SplitW Stage-1 bit-for-bit parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkSplitWStage1Parity(mlx.gpuStream()))) return error.ParityTestFailed;
}

pub fn checkExpertStripedS1S2Parity(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const env_names = [_][*:0]const u8{
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_P_BN",
        "TNX_MOE_S1_P_NSG",
        "TNX_MOE_S1_SW_BF16",
        "TNX_MOE_S1_SW_F16",
        "TNX_MOE_S1_DIRECT_PIPE",
        "TNX_MOE_RQ_FAST",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_DET5_NO_OVF_ZERO",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
    _ = setenv("TNX_MOE_S1_FAST", "0", 1);
    _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
    _ = setenv("TNX_MOE_S1_P_BN", "64", 1);
    _ = setenv("TNX_MOE_S1_P_NSG", "4", 1);
    _ = setenv("TNX_MOE_S1_SW_BF16", "0", 1);
    _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "1", 1);
    _ = setenv("TNX_MOE_RQ_FAST", "1", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S2_DET_I32", "5", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_ROWS", "24", 1);
    _ = setenv("TNX_MOE_S2_OT_F16", "0", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "0", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
    _ = setenv("TNX_MOE_S2_NREP", "1", 1);
    _ = setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "0", 1);

    const m_rows: usize = 48;
    const n_exp: usize = 16;
    const strip_sz: usize = 4;
    const n_strips: c_int = @divExact(@as(c_int, n_exp), @as(c_int, strip_sz));
    const k_dim: usize = 512;
    const inter: usize = 512;
    const topk: usize = 4;
    const total_pairs = m_rows * topk;
    const ig = @divExact(inter, 256);

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0xE57101);
    defer weights.deinit();

    const scale_ovf = mlx.mlx_array_new_float(200.0);
    defer _ = mlx.mlx_array_free(scale_ovf);
    var ws_dn_ovf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ws_dn_ovf);
    try mlx.check(mlx.mlx_multiply(&ws_dn_ovf, weights.ws_dn, scale_ovf, st));

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0xE57102, true);
    const sh_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(sh_buf);
    fillNormalBuf(sh_buf, 0xE57103, true);
    const gate_buf = try alloc.alloc(f32, m_rows);
    defer alloc.free(gate_buf);
    fillNormalBuf(gate_buf, 0xE57104, true);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0xE57105);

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
    var rt = try moeRouteTilesB256BmWithExpertOff(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();
    try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, weights.w_gu, weights.ws_gu, weights.w_dn, ws_dn_ovf, rt.tiles, rt.count, rt.rmap, rt.order, rt.expert_off, scores_bf16, sh_bf16, gate_bf16 });

    var ok = true;
    // Check MODE 9 (>8192 pairs) EXPERT_TILE_OFF invariants as well.
    {
        const big_pairs: usize = 8200;
        const big_inds = try alloc.alloc(u32, big_pairs);
        defer alloc.free(big_inds);
        for (big_inds, 0..) |*bp, bi| bp.* = @intCast((bi * 7 + 3) % n_exp);
        const big_arr = mlx.mlx_array_new_data(big_inds.ptr, &[_]c_int{@intCast(big_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(big_arr);
        var rt_big = try moeRouteTilesB256BmWithExpertOff(big_arr, @intCast(big_pairs), @intCast(n_exp), @intCast(topk), 64, st);
        defer rt_big.deinit();
        try evalSlice(&[_]mlx.mlx_array{ rt_big.count, rt_big.expert_off });
        const cnt_p = mlx.mlx_array_data_uint32(rt_big.count) orelse return error.NoHostData;
        const off_p = mlx.mlx_array_data_uint32(rt_big.expert_off) orelse return error.NoHostData;
        if (off_p[0] != 0 or off_p[n_exp] != cnt_p[0]) {
            std.debug.print("MODE 9 expert_off bounds FAIL: off[0]={d} off[E]={d} count={d}\n", .{ off_p[0], off_p[n_exp], cnt_p[0] });
            ok = false;
        }
        for (0..n_exp) |ei| {
            if (off_p[ei] > off_p[ei + 1]) {
                std.debug.print("MODE 9 expert_off monotonic FAIL at {d}\n", .{ei});
                ok = false;
                break;
            }
        }
    }

    var qa_ref = try coopGemmStage1SwigluQuantB256(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, st);
    defer qa_ref.deinit();

    var s1_st = try stripedStage1Init(rt.count, @intCast(total_pairs), @intCast(inter), st);
    defer s1_st.deinit();
    var e_lo: usize = 0;
    while (e_lo < n_exp) : (e_lo += strip_sz) {
        const e_hi = @min(n_exp, e_lo + strip_sz);
        var sl_gu = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl_gu);
        var gu_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gu_s);
        try mlx.check(mlx.mlx_slice(&sl_gu, weights.w_gu, &[_]c_int{ @intCast(e_lo), 0, 0 }, 3, &[_]c_int{ @intCast(e_hi), @intCast(2 * inter), @intCast(k_dim) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
        try mlx.check(mlx.mlx_contiguous(&gu_s, sl_gu, false, st));
        try stripedStage1Step(&s1_st, xq.q, gu_s, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, rt.expert_off, @intCast(e_lo), @intCast(e_hi), n_strips, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), st);
    }
    var qa_strip = try stripedStage1Finish(&s1_st, @intCast(total_pairs), @intCast(inter), st);
    defer qa_strip.deinit();

    try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s, qa_strip.q, qa_strip.s });
    const q_r = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
    defer alloc.free(q_r);
    const q_s = try readInt8AsI32(qa_strip.q, total_pairs * inter, st);
    defer alloc.free(q_s);
    const s_r = mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData;
    const s_s = mlx.mlx_array_data_float32(qa_strip.s) orelse return error.NoHostData;
    var q_diff: usize = 0;
    var s_diff: usize = 0;
    for (0..total_pairs * inter) |qi| {
        if (q_r[qi] != q_s[qi]) q_diff += 1;
    }
    for (0..ig * total_pairs) |si| {
        if (@as(u32, @bitCast(s_r[si])) != @as(u32, @bitCast(s_s[si]))) s_diff += 1;
    }
    if (q_diff != 0 or s_diff != 0) {
        std.debug.print("Striped S1 (MODE 36): q_diff={d} s_diff={d} -> FAIL\n", .{ q_diff, s_diff });
        ok = false;
    }

    for ([_]bool{ false, true }) |use_ovf| {
        const ws_use = if (use_ovf) ws_dn_ovf else weights.ws_dn;
        for ([_]bool{ false, true }) |with_sh| {
            _ = setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "0", 1);
            const y_ref = if (with_sh)
                try coopGemmStage2ScatterB256BmWithShared(qa_ref.q, weights.w_dn, qa_ref.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st)
            else
                try coopGemmStage2ScatterB256Bm(qa_ref.q, weights.w_dn, qa_ref.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y_ref);

            _ = setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "1", 1);
            const y_nz = if (with_sh)
                try coopGemmStage2ScatterB256BmWithShared(qa_ref.q, weights.w_dn, qa_ref.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st)
            else
                try coopGemmStage2ScatterB256Bm(qa_ref.q, weights.w_dn, qa_ref.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y_nz);

            var s2_st = try stripedStage2Init(rt.count, @intCast(m_rows), @intCast(k_dim), st);
            defer s2_st.deinit();
            var e2_lo: usize = 0;
            while (e2_lo < n_exp) : (e2_lo += strip_sz) {
                const e2_hi = @min(n_exp, e2_lo + strip_sz);
                var sl_dn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl_dn);
                var dn_s = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dn_s);
                try mlx.check(mlx.mlx_slice(&sl_dn, weights.w_dn, &[_]c_int{ @intCast(e2_lo), 0, 0 }, 3, &[_]c_int{ @intCast(e2_hi), @intCast(k_dim), @intCast(inter) }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
                try mlx.check(mlx.mlx_contiguous(&dn_s, sl_dn, false, st));
                try stripedStage2Step(&s2_st, qa_strip.q, dn_s, qa_strip.s, ws_use, rt.tiles, rt.count, rt.order, scores_bf16, rt.expert_off, @intCast(e2_lo), @intCast(e2_hi), n_strips, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), 64, st);
            }
            const y_strip = if (with_sh)
                try stripedStage2Finish(&s2_st, sh_bf16, gate_bf16, @intCast(m_rows), @intCast(k_dim), .bfloat16, st)
            else
                try stripedStage2Finish(&s2_st, null, null, @intCast(m_rows), @intCast(k_dim), .bfloat16, st);
            defer _ = mlx.mlx_array_free(y_strip);

            try evalSlice(&[_]mlx.mlx_array{ y_ref, y_nz, y_strip });
            var mm_nz: usize = 0;
            var mm_strip: usize = 0;
            const p_ref = mlx.mlx_array_data_bfloat16(y_ref) orelse return error.NoHostData;
            const p_nz = mlx.mlx_array_data_bfloat16(y_nz) orelse return error.NoHostData;
            const p_st = mlx.mlx_array_data_bfloat16(y_strip) orelse return error.NoHostData;
            for (0..m_rows * k_dim) |idx| {
                if (p_ref[idx] != p_nz[idx]) mm_nz += 1;
                if (p_ref[idx] != p_st[idx]) mm_strip += 1;
            }
            if (mm_nz != 0 or mm_strip != 0) {
                std.debug.print("Striped/NoOvfZero S2 ovf={} shared={}: mm_nz={d} mm_strip={d} -> FAIL\n", .{ use_ovf, with_sh, mm_nz, mm_strip });
                ok = false;
            }
        }
    }
    return ok;
}

pub fn checkStage2OtRows24Parity(st: mlx.mlx_stream) !bool {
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
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_DET5_NO_OVF_ZERO",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_S2_DET_I32", "5", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_F16", "0", 1);

    const m_rows: usize = 77;
    const n_exp: usize = 8;
    const k_dim: usize = 512;
    const inter: usize = 512;
    const topk: usize = 8;
    const total_pairs = m_rows * topk;

    var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0x024701);
    defer weights.deinit();

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x024702, true);
    const sh_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(sh_buf);
    fillNormalBuf(sh_buf, 0x024703, true);
    const gate_buf = try alloc.alloc(f32, m_rows);
    defer alloc.free(gate_buf);
    fillNormalBuf(gate_buf, 0x024704, true);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0x024705);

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

    var qa = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
    defer qa.deinit();
    try evalSlice(&[_]mlx.mlx_array{ qa.q, qa.s, weights.w_dn, weights.ws_dn, sh_bf16, gate_bf16, scores_bf16, rt.tiles, rt.count, rt.order });

    _ = setenv("TNX_MOE_S2_OT_ROWS", "32", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "0", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
    _ = setenv("TNX_MOE_S2_NREP", "1", 1);
    _ = setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "0", 1);
    const y_ref = try coopGemmStage2ScatterB256BmWithShared(qa.q, weights.w_dn, qa.s, weights.ws_dn, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
    defer _ = mlx.mlx_array_free(y_ref);
    try evalSlice(&[_]mlx.mlx_array{y_ref});

    const OtArm = struct { name: []const u8, tilex: [*:0]const u8, pair: [*:0]const u8, nrep: [*:0]const u8, nz: [*:0]const u8 };
    const ot_arms = [_]OtArm{
        .{ .name = "ot24_p1_nrep1", .tilex = "0", .pair = "1", .nrep = "1", .nz = "0" },
        .{ .name = "ot24_p1_nrep2", .tilex = "1", .pair = "1", .nrep = "2", .nz = "0" },
        .{ .name = "ot24_p2", .tilex = "0", .pair = "2", .nrep = "1", .nz = "0" },
        .{ .name = "ot24_nz", .tilex = "1", .pair = "1", .nrep = "2", .nz = "1" },
    };

    var ok = true;
    _ = setenv("TNX_MOE_S2_OT_ROWS", "24", 1);
    for (ot_arms) |arm| {
        _ = setenv("TNX_MOE_S2_TILEX", arm.tilex, 1);
        _ = setenv("TNX_MOE_S2_PAIR", arm.pair, 1);
        _ = setenv("TNX_MOE_S2_NREP", arm.nrep, 1);
        _ = setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", arm.nz, 1);

        const y_arm = try coopGemmStage2ScatterB256BmWithShared(qa.q, weights.w_dn, qa.s, weights.ws_dn, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
        defer _ = mlx.mlx_array_free(y_arm);
        try evalSlice(&[_]mlx.mlx_array{y_arm});

        var mm: usize = 0;
        const p_ref = mlx.mlx_array_data_bfloat16(y_ref) orelse return error.NoHostData;
        const p_a = mlx.mlx_array_data_bfloat16(y_arm) orelse return error.NoHostData;
        for (0..m_rows * k_dim) |idx| {
            if (p_ref[idx] != p_a[idx]) mm += 1;
        }
        if (mm != 0) {
            std.debug.print("OT_ROWS=24 {s}: mismatches={d} -> FAIL\n", .{ arm.name, mm });
            ok = false;
        }
    }
    return ok;
}

test "gpu-nax: hint8_moe_fused EXPERT_TILE_OFF + E_RANGE striped S1/S2 bit-for-bit parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkExpertStripedS1S2Parity(mlx.gpuStream()))) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused Stage-2 OT_ROWS=24 bit-for-bit parity vs OT_ROWS=32" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try checkStage2OtRows24Parity(mlx.gpuStream()))) return error.ParityTestFailed;
}

const WAVE5B_HINT4_LUT_G16 = [16][16]i8{
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ -42, -32, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ -48, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ -60, -45, -35, -28, -21, -14, -9, -3, 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ -66, -50, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ -72, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ -78, -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ -83, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ -90, -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ -94, -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127 },
};

fn unpackHint4LutG16Cpu(w_q: []const u8, w_m: []const u64, n_rows: usize, k_dim: usize, out_i8: []i8) void {
    const kg = @divExact(k_dim, 256);
    const half_k = @divExact(k_dim, 2);
    for (0..n_rows) |row_idx| {
        const wq_row = w_q[row_idx * half_k .. (row_idx + 1) * half_k];
        const wm_row = w_m[row_idx * kg .. (row_idx + 1) * kg];
        const out_row = out_i8[row_idx * k_dim .. (row_idx + 1) * k_dim];
        for (0..kg) |g| {
            const m64 = wm_row[g];
            for (0..16) |st16| {
                const m4: usize = @intCast((m64 >> @intCast(4 * st16)) & 0xF);
                const k_base = g * 256 + st16 * 16;
                for (0..8) |b_idx| {
                    const byte_v = wq_row[k_base / 2 + b_idx];
                    out_row[k_base + 2 * b_idx] = WAVE5B_HINT4_LUT_G16[m4][@intCast(byte_v & 0xF)];
                    out_row[k_base + 2 * b_idx + 1] = WAVE5B_HINT4_LUT_G16[m4][@intCast(byte_v >> 4)];
                }
            }
        }
    }
}

pub fn runWave5bMoeS1Parity(st: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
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
        "TNX_MOE_RQ_FAST",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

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
    _ = setenv("TNX_MOE_S1_P_NSG", "8", 1);
    _ = setenv("TNX_MOE_S1_P_TBATCH", "1", 1);
    _ = setenv("TNX_MOE_S1_PAIR", "1", 1);
    _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S1_P_OVERLAP", "0", 1);
    _ = setenv("TNX_MOE_S1_FAST_SILU", "0", 1);
    _ = setenv("TNX_MOE_S1_SW_BF16", "1", 1);
    _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "2", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
    _ = setenv("TNX_MOE_RQ_FAST", "1", 1);

    const m_rows: usize = 160;
    const n_exp: usize = 16;
    const topk: usize = 8;
    const k_dim: usize = 512;
    const inter: usize = 512;
    const total_pairs = m_rows * topk;
    const kg = @divExact(k_dim, 256);
    const ig = @divExact(inter, 256);
    const w_rows = n_exp * 2 * inter;

    var prng = std.Random.DefaultPrng.init(0x5B2B_2026);
    const rng = prng.random();

    const w_q_buf = try alloc.alloc(u8, w_rows * (k_dim / 2));
    defer alloc.free(w_q_buf);
    for (w_q_buf) |*b| b.* = rng.int(u8);

    const w_m_buf = try alloc.alloc(u64, w_rows * kg);
    defer alloc.free(w_m_buf);
    for (w_m_buf) |*m_val| m_val.* = rng.int(u64);

    const ws_buf = try alloc.alloc(f32, w_rows * kg);
    defer alloc.free(ws_buf);
    for (ws_buf) |*s_val| s_val.* = (0.5 + rng.float(f32)) / 256.0;

    const w_i8_buf = try alloc.alloc(i8, w_rows * k_dim);
    defer alloc.free(w_i8_buf);
    unpackHint4LutG16Cpu(w_q_buf, w_m_buf, w_rows, k_dim, w_i8_buf);

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x5B2B_0001, true);

    // Skewed routing across E=16 covering paired (64,64), paired partial (64,32)/(64,16),
    // unpaired full (64,0), unpaired partial (32,0)/(16,0), and multi-tile experts.
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const g0_set = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const g1_set = [_]u32{ 0, 1, 2, 3, 8, 9, 10, 11 };
    const g2_set = [_]u32{ 0, 1, 4, 5, 8, 9, 12, 13 };
    const g3_set = [_]u32{ 0, 2, 6, 8, 10, 12, 14, 15 };
    for (0..m_rows) |tok| {
        const set = if (tok < 64) g0_set else if (tok < 128) g1_set else if (tok < 144) g2_set else g3_set;
        for (0..topk) |t_i| {
            inds_buf[tok * topk + t_i] = set[t_i];
        }
    }

    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf16);
    try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));
    var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
    defer xq.deinit();

    const w_q_arr = mlx.mlx_array_new_data(w_q_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_q_arr);
    const w_m_arr = mlx.mlx_array_new_data(w_m_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(kg) }, 3, .uint64);
    defer _ = mlx.mlx_array_free(w_m_arr);
    const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(kg) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_arr);
    const w_i8_arr = mlx.mlx_array_new_data(w_i8_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim) }, 3, .int8);
    defer _ = mlx.mlx_array_free(w_i8_arr);

    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
    defer rt.deinit();
    try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, w_q_arr, w_m_arr, ws_arr, w_i8_arr, rt.tiles, rt.count, rt.rmap });

    var qa_ref = try coopGemmStage1SwigluQuantB256Bm(
        xq.q,
        w_i8_arr,
        xq.s,
        ws_arr,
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
    defer qa_ref.deinit();
    try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s });
    const ref_q = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
    defer alloc.free(ref_q);
    const ref_s = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

    var ok = true;
    for ([_]c_int{ 1, 2 }) |tp| {
        var first_q: ?[]i32 = null;
        defer if (first_q) |fq| alloc.free(fq);
        var first_s: ?[]f32 = null;
        defer if (first_s) |fs| alloc.free(fs);

        for (0..4) |rep| {
            var qa_got = try coopGemmStage1Hint4lInlineSwigluQuantB256(
                xq.q,
                w_q_arr,
                w_m_arr,
                xq.s,
                ws_arr,
                rt.tiles,
                rt.count,
                rt.rmap,
                @intCast(total_pairs),
                rt.max_tiles,
                @intCast(inter),
                @intCast(k_dim),
                true,
                tp,
                st,
            );
            defer qa_got.deinit();
            try evalSlice(&[_]mlx.mlx_array{ qa_got.q, qa_got.s });

            const got_q = try readInt8AsI32(qa_got.q, total_pairs * inter, st);
            defer alloc.free(got_q);
            const got_s = (mlx.mlx_array_data_float32(qa_got.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

            var q_mm: usize = 0;
            var s_mm: usize = 0;
            for (0..total_pairs * inter) |idx| {
                if (got_q[idx] != ref_q[idx]) q_mm += 1;
            }
            for (0..ig * total_pairs) |idx| {
                if (!std.math.isFinite(got_s[idx]) or @as(u32, @bitCast(got_s[idx])) != @as(u32, @bitCast(ref_s[idx]))) {
                    s_mm += 1;
                }
            }
            if (q_mm != 0 or s_mm != 0) {
                std.debug.print("Wave5bMoeS1Parity tile_pair={d} rep={d} vs MODE 36: q_mm={d} s_mm={d} -> FAIL\n", .{ tp, rep, q_mm, s_mm });
                ok = false;
            }

            if (rep == 0) {
                first_q = try alloc.dupe(i32, got_q);
                first_s = try alloc.dupe(f32, got_s);
            } else {
                var det_q_mm: usize = 0;
                var det_s_mm: usize = 0;
                const fq_sl = first_q.?;
                const fs_sl = first_s.?;
                for (0..total_pairs * inter) |idx| {
                    if (got_q[idx] != fq_sl[idx]) det_q_mm += 1;
                }
                for (0..ig * total_pairs) |idx| {
                    if (@as(u32, @bitCast(got_s[idx])) != @as(u32, @bitCast(fs_sl[idx]))) det_s_mm += 1;
                }
                if (det_q_mm != 0 or det_s_mm != 0) {
                    std.debug.print("Wave5bMoeS1Parity tile_pair={d} rep={d} determinism: q_mm={d} s_mm={d} -> FAIL\n", .{ tp, rep, det_q_mm, det_s_mm });
                    ok = false;
                }
            }
        }
    }
    if (!ok) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused Wave 5B HINT4L inline S1 parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runWave5bMoeS1Parity(mlx.gpuStream());
}

pub fn runWave5yMoeParityAndBench(st: mlx.mlx_stream) !bool {
    const alloc = std.heap.c_allocator;
    const root = @import("../root.zig");
    const env_names = [_][*:0]const u8{
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S1_PREGATHER",
        "TNX_MOE_S1_FAST",
        "TNX_MOE_S1_RESIDENT",
        "TNX_MOE_S1_SPLIT",
        "TNX_MOE_S1_SPLIT_DIRECT",
        "TNX_MOE_S1_DIRECT_FUSED",
        "TNX_MOE_S1_DIRECT_PIPE",
        "TNX_MOE_S1_M36_OVERLAP",
        "TNX_MOE_S1_M36_OPA",
        "TNX_MOE_S1_P_BN",
        "TNX_MOE_S1_P_NSG",
        "TNX_MOE_S1_P_TILEX",
        "TNX_MOE_S1_SW_BF16",
        "TNX_MOE_S1_SW_F16",
        "TNX_MOE_S1_FAST_SILU",
        "TNX_MOE_RQ_FAST",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_S2_BM",
        "TNX_MOE_S2_BN",
        "TNX_MOE_S2_NSG",
        "TNX_MOE_S2_OT_ROWS",
        "TNX_MOE_S2_OT_F16",
        "TNX_MOE_S2_TILEX",
        "TNX_MOE_S2_PAIR",
        "TNX_MOE_S2_NREP",
        "TNX_MOE_S2_DET5_NO_OVF_ZERO",
        "TNX_MOE_S2_DET5_ROWCHECK",
        "TNX_MOE_S2_COMPACT_SMEM",
        "TNX_MOE_S2_KG2_OVERLAP",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S1_PREGATHER", "1", 1);
    _ = setenv("TNX_MOE_S1_FAST", "0", 1);
    _ = setenv("TNX_MOE_S1_RESIDENT", "0", 1);
    _ = setenv("TNX_MOE_S1_SPLIT", "1", 1);
    _ = setenv("TNX_MOE_S1_SPLIT_DIRECT", "1", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_FUSED", "0", 1);
    _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "1", 1);
    _ = setenv("TNX_MOE_S1_M36_OPA", "0", 1);
    _ = setenv("TNX_MOE_S1_P_BN", "64", 1);
    _ = setenv("TNX_MOE_S1_P_NSG", "4", 1);
    _ = setenv("TNX_MOE_S1_P_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S1_SW_BF16", "1", 1);
    _ = setenv("TNX_MOE_S1_SW_F16", "0", 1);
    _ = setenv("TNX_MOE_S1_FAST_SILU", "0", 1);
    _ = setenv("TNX_MOE_RQ_FAST", "1", 1);

    _ = setenv("TNX_MOE_S2_DET_I32", "5", 1);
    _ = setenv("TNX_MOE_S2_FAST", "0", 1);
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
    _ = setenv("TNX_MOE_S2_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_BN", "128", 1);
    _ = setenv("TNX_MOE_S2_NSG", "8", 1);
    _ = setenv("TNX_MOE_S2_OT_ROWS", "32", 1);
    _ = setenv("TNX_MOE_S2_OT_F16", "0", 1);
    _ = setenv("TNX_MOE_S2_TILEX", "1", 1);
    _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
    _ = setenv("TNX_MOE_S2_NREP", "1", 1);
    _ = setenv("TNX_MOE_S2_DET5_NO_OVF_ZERO", "1", 1);
    _ = setenv("TNX_MOE_S2_DET5_ROWCHECK", "1", 1);

    var ok = true;

    // 1. E=256, K=2048, INTER=512, M=8192, topk=8 parity + 40L isolated microbench
    {
        const m_rows: usize = 8192;
        const n_exp: usize = 256;
        const k_dim: usize = 2048;
        const inter: usize = 512;
        const topk: usize = 8;
        const total_pairs = m_rows * topk;
        const ig = @divExact(inter, 256);

        var weights = try makeRandomMoeWeights(n_exp, k_dim, inter, 0x5E2026);
        defer weights.deinit();

        const x_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, 0x5E2027, true);
        const sh_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(sh_buf);
        fillNormalBuf(sh_buf, 0x5E2028, false);
        const gate_buf = try alloc.alloc(f32, m_rows);
        defer alloc.free(gate_buf);
        fillNormalBuf(gate_buf, 0x5E2029, false);

        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0x5E202A);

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

        const gate_f32 = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_rows), 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(gate_f32);
        var gate_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_bf16);
        try mlx.check(mlx.mlx_astype(&gate_bf16, gate_f32, .bfloat16, st));

        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf16);
        try mlx.check(mlx.mlx_astype(&scores_bf16, scores_f32, .bfloat16, st));

        var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
        defer xq.deinit();

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, st);
        defer rt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ xq.q, xq.s, weights.w_gu, weights.ws_gu, weights.w_dn, weights.ws_dn, sh_bf16, gate_bf16, scores_bf16, rt.tiles, rt.count, rt.rmap, rt.order });

        // Stage-1 MODE 36 PIPE_T=0 & PIPE_T=1 M36_OVERLAP parity & 40L timing
        _ = setenv("TNX_MOE_S1_M36_OVERLAP", "0", 1);
        var qa_ref = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa_ref.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qa_ref.q, qa_ref.s });
        const ref_q = try readInt8AsI32(qa_ref.q, total_pairs * inter, st);
        defer alloc.free(ref_q);
        const ref_s = (mlx.mlx_array_data_float32(qa_ref.s) orelse return error.NoHostData)[0 .. ig * total_pairs];

        const iters: usize = 3;
        const S1Arm = struct { pipe: [*:0]const u8, ov: [*:0]const u8 };
        const m36_arms = [_]S1Arm{
            .{ .pipe = "0", .ov = "0" },
            .{ .pipe = "0", .ov = "1" },
            .{ .pipe = "1", .ov = "0" },
            .{ .pipe = "1", .ov = "1" },
            .{ .pipe = "1", .ov = "2" },
        };
        for (m36_arms) |s1arm| {
            _ = setenv("TNX_MOE_S1_DIRECT_PIPE", s1arm.pipe, 1);
            _ = setenv("TNX_MOE_S1_M36_OVERLAP", s1arm.ov, 1);
            var qa_arm = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
            defer qa_arm.deinit();
            try evalSlice(&[_]mlx.mlx_array{ qa_arm.q, qa_arm.s });

            {
                const got_q = try readInt8AsI32(qa_arm.q, total_pairs * inter, st);
                defer alloc.free(got_q);
                const got_s = (mlx.mlx_array_data_float32(qa_arm.s) orelse return error.NoHostData)[0 .. ig * total_pairs];
                var q_mm: usize = 0;
                var s_mm: usize = 0;
                for (0..total_pairs * inter) |qi| {
                    if (got_q[qi] != ref_q[qi]) q_mm += 1;
                }
                for (0..ig * total_pairs) |si| {
                    if (@as(u32, @bitCast(got_s[si])) != @as(u32, @bitCast(ref_s[si]))) s_mm += 1;
                }
                if (q_mm != 0 or s_mm != 0) {
                    std.debug.print("[Wave5Y] S1 MODE36 PIPE_T={s} M36_OVERLAP={s} parity FAIL: q_mm={d} s_mm={d}\n", .{ s1arm.pipe, s1arm.ov, q_mm, s_mm });
                    ok = false;
                }
            }

            var qa_b: [3]QuantI8 = undefined;
            var qev_b: [6]mlx.mlx_array = @splat(.{ .ctx = null });
            const t0 = nowNs();
            for (0..iters) |i| {
                qa_b[i] = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
                qev_b[i * 2 + 0] = qa_b[i].q;
                qev_b[i * 2 + 1] = qa_b[i].s;
            }
            try evalSlice(&qev_b);
            const ms_1l = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (0..iters) |i| qa_b[i].deinit();
            std.debug.print("  [Wave5Y] S1 MODE36 PIPE_T={s} M36_OVERLAP={s} (E=256,K=2048,INTER=512,M=8192): 1L={d:.3}ms 40L={d:.2}ms\n", .{
                s1arm.pipe, s1arm.ov, ms_1l, ms_1l * 40.0,
            });
        }
        _ = setenv("TNX_MOE_S1_DIRECT_PIPE", "1", 1);
        _ = setenv("TNX_MOE_S1_M36_OVERLAP", "0", 1);

        // Stage-2 MODE 2 DET5 (TILE_PAIR=1 & TILE_PAIR=2) KG2_OVERLAP parity & 40L timing
        _ = setenv("TNX_MOE_S2_COMPACT_SMEM", "0", 1);
        _ = setenv("TNX_MOE_S2_KG2_OVERLAP", "0", 1);
        _ = setenv("TNX_MOE_S2_PAIR", "1", 1);
        const y_ref = try coopGemmStage2ScatterB256BmWithShared(qa_ref.q, weights.w_dn, qa_ref.s, weights.ws_dn, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
        defer _ = mlx.mlx_array_free(y_ref);
        try evalSlice(&[_]mlx.mlx_array{y_ref});
        const p_ref = mlx.mlx_array_data_bfloat16(y_ref) orelse return error.NoHostData;

        const S2Arm = struct { label: []const u8, pair: [*:0]const u8, compact: [*:0]const u8, overlap: [*:0]const u8 };
        const s2_arms = [_]S2Arm{
            .{ .label = "pair1_base(0,0)", .pair = "1", .compact = "0", .overlap = "0" },
            .{ .label = "pair1_ovl(0,1)", .pair = "1", .compact = "0", .overlap = "1" },
            .{ .label = "pair2_base(0,0)", .pair = "2", .compact = "0", .overlap = "0" },
            .{ .label = "pair2_ovl(0,1)", .pair = "2", .compact = "0", .overlap = "1" },
        };
        for (s2_arms) |arm| {
            _ = setenv("TNX_MOE_S2_PAIR", arm.pair, 1);
            _ = setenv("TNX_MOE_S2_COMPACT_SMEM", arm.compact, 1);
            _ = setenv("TNX_MOE_S2_KG2_OVERLAP", arm.overlap, 1);
            const y_arm = try coopGemmStage2ScatterB256BmWithShared(qa_ref.q, weights.w_dn, qa_ref.s, weights.ws_dn, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y_arm);
            try evalSlice(&[_]mlx.mlx_array{y_arm});
            const p_arm = mlx.mlx_array_data_bfloat16(y_arm) orelse return error.NoHostData;
            var mm: usize = 0;
            for (0..m_rows * k_dim) |idx| {
                if (p_ref[idx] != p_arm[idx]) mm += 1;
            }
            if (mm != 0) {
                std.debug.print("[Wave5Y] S2 MODE2 {s} parity FAIL: mismatches={d}\n", .{ arm.label, mm });
                ok = false;
            }

            var s2_b: [3]mlx.mlx_array = @splat(.{ .ctx = null });
            const ts2 = nowNs();
            for (0..iters) |i| {
                s2_b[i] = try coopGemmStage2ScatterB256BmWithShared(qa_ref.q, weights.w_dn, qa_ref.s, weights.ws_dn, rt.tiles, rt.count, rt.order, scores_bf16, sh_bf16, gate_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, st);
            }
            try evalSlice(&s2_b);
            const ms_1l = @as(f64, @floatFromInt(nowNs() - ts2)) / (@as(f64, @floatFromInt(iters)) * 1_000_000.0);
            for (s2_b) |a| _ = mlx.mlx_array_free(a);
            std.debug.print("  [Wave5Y] S2 MODE2 DET5 {s} (E=256,K=2048,INTER=512,M=8192): 1L={d:.3}ms 40L={d:.2}ms\n", .{
                arm.label, ms_1l, ms_1l * 40.0,
            });
        }
    }

    // 2. Stage-2 DET5 overflow + DET5_ROWCHECK={0, 1} 0-ULP parity check
    {
        const m_ovf: usize = 32;
        const n_exp_ovf: usize = 16;
        const k_dim: usize = 2048;
        const inter: usize = 512;
        const topk: usize = 4;
        const total_pairs = m_ovf * topk;

        var weights = try makeRandomMoeWeights(n_exp_ovf, k_dim, inter, 0x5E0BF1);
        defer weights.deinit();

        const scale_ovf = mlx.mlx_array_new_float(500.0);
        defer _ = mlx.mlx_array_free(scale_ovf);
        var ws_dn_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_dn_ovf);
        try mlx.check(mlx.mlx_multiply(&ws_dn_ovf, weights.ws_dn, scale_ovf, st));

        const x_buf = try alloc.alloc(f32, m_ovf * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, 0x5E0BF2, true);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_ovf, topk, n_exp_ovf, 0x5E0BF3);

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_ovf), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, st));

        const scores_f32 = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_ovf), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores_f32);
        var scores_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_bf16);
        try mlx.check(mlx.mlx_astype(&scores_bf16, scores_f32, .bfloat16, st));

        var xq = try root.quantizeI8(x_bf16, bf64.Format.hint8(k_dim).?, .x, st);
        defer xq.deinit();

        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp_ovf), @intCast(topk), 64, st);
        defer rt.deinit();

        _ = setenv("TNX_MOE_S1_M36_OVERLAP", "0", 1);
        var qa = try coopGemmStage1SwigluQuantB256Bm(xq.q, weights.w_gu, xq.s, weights.ws_gu, rt.tiles, rt.count, rt.rmap, @intCast(total_pairs), rt.max_tiles, @intCast(inter), @intCast(k_dim), true, 64, st);
        defer qa.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qa.q, qa.s, weights.w_dn, ws_dn_ovf, rt.tiles, rt.count, rt.order, scores_bf16 });

        for ([_][*:0]const u8{ "0", "1" }) |rc_str| {
            _ = setenv("TNX_MOE_S2_DET5_ROWCHECK", rc_str, 1);
            _ = setenv("TNX_MOE_S2_COMPACT_SMEM", "0", 1);
            _ = setenv("TNX_MOE_S2_KG2_OVERLAP", "0", 1);
            const y_ref = try coopGemmStage2ScatterB256Bm(qa.q, weights.w_dn, qa.s, ws_dn_ovf, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_ovf), @intCast(topk), .bfloat16, 64, st);
            defer _ = mlx.mlx_array_free(y_ref);
            try evalSlice(&[_]mlx.mlx_array{y_ref});
            const p_ref = mlx.mlx_array_data_bfloat16(y_ref) orelse return error.NoHostData;

            for ([_]struct { c: [*:0]const u8, o: [*:0]const u8 }{
                .{ .c = "1", .o = "0" },
                .{ .c = "1", .o = "1" },
            }) |arm| {
                _ = setenv("TNX_MOE_S2_COMPACT_SMEM", arm.c, 1);
                _ = setenv("TNX_MOE_S2_KG2_OVERLAP", arm.o, 1);
                const y_arm = try coopGemmStage2ScatterB256Bm(qa.q, weights.w_dn, qa.s, ws_dn_ovf, rt.tiles, rt.count, rt.order, scores_bf16, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_ovf), @intCast(topk), .bfloat16, 64, st);
                defer _ = mlx.mlx_array_free(y_arm);
                try evalSlice(&[_]mlx.mlx_array{y_arm});
                const p_arm = mlx.mlx_array_data_bfloat16(y_arm) orelse return error.NoHostData;
                var mm: usize = 0;
                for (0..m_ovf * k_dim) |idx| {
                    if (p_ref[idx] != p_arm[idx]) mm += 1;
                }
                if (mm != 0) {
                    std.debug.print("[Wave5Y] S2 DET5 overflow rc={s} ({s},{s}) FAIL: mismatches={d}\n", .{ rc_str, arm.c, arm.o, mm });
                    ok = false;
                }
            }
        }
    }

    return ok;
}

test "gpu-nax: Wave 5Y MoE S2 compact-smem and S1 M36 overlap parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    if (!(try runWave5yMoeParityAndBench(mlx.gpuStream()))) return error.ParityTestFailed;
}

/// Regression parity checks for Wave 2C MoE, W8A16_ROT_X, and HINT4L unpack fixes:
/// (a) `FUSED_MOE_MODE == 29` (`TNX_MOE_S2_FAST=1`) with `DET_I32_MODE == 5` on aligned & unaligned `N_OUT`;
/// (b) `W8A16_ROT_X == 1` (`hint8_w8a16_b256`) at `K=2048` after the `sg_x_ptr` WAR barrier fix;
/// (c) HINT4L unpack (`UNPACK_V3_TG_STAGE=1` & default) with non-32-aligned `total_chunks32`.
pub fn runBugfixMoeDecodeParity(s: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const env_names = [_][*:0]const u8{
        "TNX_MOE_S2_FAST",
        "TNX_MOE_S2_DET_I32",
        "TNX_MOE_S2_DIRECT",
        "TNX_MOE_S2_NO_ATOMIC",
        "TNX_MOE_S2_SORTED",
        "TNX_MOE_S2_SLOT_SCATTER",
        "TNX_MOE_EXPERT_PERSIST",
        "TNX_MOE_S2_FAST_BM",
        "TNX_MOE_S2_FAST_BM128",
        "TNX_MOE_S2_FAST_BN",
        "TNX_MOE_S2_FAST_NSG",
        "TNX_MOE_S2_FAST_OT_ROWS",
        "TNX_MOE_S2_FAST_SC_SMEM",
    };
    var saved: [env_names.len]SavedEnv = undefined;
    for (env_names, 0..) |nm, idx| saved[idx] = try SavedEnv.save(nm);
    defer for (saved) |sv| sv.restore();

    var ok = true;

    // (a) FUSED_MOE_MODE == 29 (TNX_MOE_S2_FAST=1) + DET_I32_MODE == 5 on aligned & unaligned N_OUT
    _ = setenv("TNX_MOE_S2_DIRECT", "0", 1);
    _ = setenv("TNX_MOE_S2_NO_ATOMIC", "0", 1);
    _ = setenv("TNX_MOE_S2_SORTED", "0", 1);
    _ = setenv("TNX_MOE_S2_SLOT_SCATTER", "0", 1);
    _ = setenv("TNX_MOE_EXPERT_PERSIST", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST_BM", "64", 1);
    _ = setenv("TNX_MOE_S2_FAST_BM128", "0", 1);
    _ = setenv("TNX_MOE_S2_FAST_NSG", "4", 1);
    _ = setenv("TNX_MOE_S2_FAST_OT_ROWS", "32", 1);
    _ = setenv("TNX_MOE_S2_FAST_SC_SMEM", "1", 1);

    for ([_]usize{ 512, 260 }) |k_dim| {
        const m_rows: usize = 33;
        const n_exp: usize = 8;
        const inter: usize = 512;
        const topk: usize = 8;
        const total_pairs = m_rows * topk;
        const ig = @divExact(inter, 256);

        var prng = std.Random.DefaultPrng.init(0x2C0A_0000 + k_dim);
        const rng = prng.random();

        const act_q_buf = try alloc.alloc(i8, total_pairs * inter);
        defer alloc.free(act_q_buf);
        const act_s_buf = try alloc.alloc(f32, ig * total_pairs);
        defer alloc.free(act_s_buf);
        const dn_q_buf = try alloc.alloc(i8, n_exp * k_dim * inter);
        defer alloc.free(dn_q_buf);
        const dn_s_buf = try alloc.alloc(f32, n_exp * k_dim * ig);
        defer alloc.free(dn_s_buf);

        for (std.mem.bytesAsSlice(u64, act_q_buf)) |*v| v.* = rng.int(u64);
        for (std.mem.bytesAsSlice(u64, dn_q_buf)) |*v| v.* = rng.int(u64);
        for (act_s_buf) |*sp| sp.* = 0.01 + 0.005 * rng.float(f32);
        for (dn_s_buf) |*sp| sp.* = 0.003 + 0.002 * rng.float(f32);

        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_rows, topk, n_exp, 0x2C0A_1000 + k_dim);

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
        try mlx.check(mlx.mlx_astype(&sc_bf, sc_f32, .bfloat16, s));

        const ovf_scale = mlx.mlx_array_new_float(200.0);
        defer _ = mlx.mlx_array_free(ovf_scale);
        var ws_dn_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ws_dn_ovf);
        try mlx.check(mlx.mlx_multiply(&ws_dn_ovf, ws_dn, ovf_scale, s));

        var rt = try moeRouteTilesB256Bm(inds_arr, @intCast(total_pairs), @intCast(n_exp), @intCast(topk), 64, s);
        defer rt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ act_q, act_s, w_dn, ws_dn, ws_dn_ovf, sc_bf, rt.tiles, rt.count, rt.order });

        for ([_]bool{ false, true }) |use_ovf| {
            const ws_use = if (use_ovf) ws_dn_ovf else ws_dn;
            _ = setenv("TNX_MOE_S2_FAST", "0", 1);
            _ = setenv("TNX_MOE_S2_DET_I32", "2", 1);
            const y_ref = try coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_use, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, s);
            defer _ = mlx.mlx_array_free(y_ref);

            _ = setenv("TNX_MOE_S2_FAST", "1", 1);
            _ = setenv("TNX_MOE_S2_FAST_BN", "64", 1);
            _ = unsetenv("TNX_MOE_S2_DET_I32");
            const y_def = try coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_use, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, s);
            defer _ = mlx.mlx_array_free(y_def);

            _ = setenv("TNX_MOE_S2_DET_I32", "5", 1);
            const y_rep = try coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_use, rt.tiles, rt.count, rt.order, sc_bf, @intCast(total_pairs), rt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_rows), @intCast(topk), .bfloat16, 64, s);
            defer _ = mlx.mlx_array_free(y_rep);

            try evalSlice(&[_]mlx.mlx_array{ y_ref, y_def, y_rep });
            var mm: usize = 0;
            var rep_mm: usize = 0;
            for (0..m_rows * k_dim) |idx| {
                const b_ref = host.bf16Bits(@floatCast(arrays.outAt(y_ref, .bfloat16, idx)));
                const b_def = host.bf16Bits(@floatCast(arrays.outAt(y_def, .bfloat16, idx)));
                const b_rep = host.bf16Bits(@floatCast(arrays.outAt(y_rep, .bfloat16, idx)));
                if (b_ref != b_def) mm += 1;
                if (b_def != b_rep) rep_mm += 1;
            }
            if (mm != 0 or rep_mm != 0) {
                std.debug.print("bugfix MODE29 DET5 K={d} ovf={}: mm={d} rep_mm={d} -> FAIL\n", .{ k_dim, use_ovf, mm, rep_mm });
                ok = false;
            }
        }
    }

    // (b) W8A16_ROT_X == 1 (hint8_w8a16_b256.metal) at K=2048 after WAR barrier fix
    {
        const w8a16 = @import("hint8_w8a16_b256.zig");
        const k_rot: usize = 2048;
        const n_rot: usize = 128;
        const nb_rot: usize = @divExact(k_rot, 256);
        var prng = std.Random.DefaultPrng.init(0x2C0B_2048);
        const rng = prng.random();

        const wq_buf = try alloc.alloc(i8, n_rot * k_rot);
        defer alloc.free(wq_buf);
        const ws_buf = try alloc.alloc(f32, nb_rot * n_rot);
        defer alloc.free(ws_buf);
        for (wq_buf) |*qp| qp.* = rng.intRangeAtMost(i8, -127, 127);
        for (ws_buf) |*sp| sp.* = 0.005 + 0.01 * rng.float(f32);

        const wq_arr = mlx.mlx_array_new_data(wq_buf.ptr, &[_]c_int{ @intCast(n_rot), @intCast(k_rot) }, 2, .int8);
        defer _ = mlx.mlx_array_free(wq_arr);
        const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(nb_rot), @intCast(n_rot) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ws_arr);

        for ([_]usize{ 1, 4 }) |m_rot| {
            const x_buf = try alloc.alloc(f32, m_rot * k_rot);
            defer alloc.free(x_buf);
            fillNormalBuf(x_buf, 0x2C0B_0000 + m_rot, true);
            const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rot), @intCast(k_rot) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x_f32);
            var x_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_bf);
            try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, s));
            const x_pre = try hint8_gemv.rotateHint8XWithDtype(x_bf, .bfloat16, s);
            defer _ = mlx.mlx_array_free(x_pre);
            try evalSlice(&[_]mlx.mlx_array{ x_bf, x_pre, wq_arr, ws_arr });

            const got_v = try alloc.alloc(f64, m_rot * n_rot);
            defer alloc.free(got_v);
            const ref_v = try alloc.alloc(f64, m_rot * n_rot);
            defer alloc.free(ref_v);

            for ([_][2]c_int{ .{ 64, 2 }, .{ 32, 4 } }) |cfg_bk| {
                const y_ref = try w8a16.gemvW8a16B256PreRotatedWithOpts(x_pre, wq_arr, ws_arr, .bfloat16, cfg_bk[0], cfg_bk[1], s);
                defer _ = mlx.mlx_array_free(y_ref);
                const y_rot = try w8a16.gemvW8a16B256WithOpts(x_bf, wq_arr, ws_arr, .bfloat16, cfg_bk[0], cfg_bk[1], s);
                defer _ = mlx.mlx_array_free(y_rot);
                try evalSlice(&[_]mlx.mlx_array{ y_ref, y_rot });
                for (0..m_rot * n_rot) |idx| {
                    ref_v[idx] = arrays.outAt(y_ref, .bfloat16, idx);
                    got_v[idx] = arrays.outAt(y_rot, .bfloat16, idx);
                }
                const l2 = relL2Slice(got_v, ref_v);
                if (!std.math.isFinite(l2) or l2 > 5e-3) {
                    std.debug.print("bugfix W8A16_ROT_X M={d} K=2048 bn={d} ks={d}: rel_l2={e:.3} -> FAIL\n", .{ m_rot, cfg_bk[0], cfg_bk[1], l2 });
                    ok = false;
                }
            }
        }
    }

    // (c) HINT4L unpack (UNPACK_V3_TG_STAGE=1 & default) with non-32-aligned total_chunks32
    try @import("../hint4l/moe.zig").runBugfixUnpackParity(s);

    std.debug.print("gpu-nax hint8_moe_fused: bugfix Wave 2C parity (MODE29 DET5 + W8A16_ROT_X + HINT4L unpack) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}

test "gpu-nax: hint8_moe_fused Wave 2C bugfix parity" {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    try runBugfixMoeDecodeParity(mlx.gpuStream());
}

/// DIRECT=1 regression: explicit DET5 and default DET2 against an exact host oracle.
/// Includes repeated dispatches and overflow beyond DET5's log capacity under default DET2.
/// Kept separate so callers can run this without the broader MoE parity/benchmark helpers.
pub fn runDirectScatterDet5Regression(s: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(s) or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const settings = [_]struct { name: [*:0]const u8, value: [*:0]const u8 }{
        .{ .name = "TNX_MOE_S2_DIRECT", .value = "0" },
        .{ .name = "TNX_MOE_S2_DET_I32", .value = "2" },
        .{ .name = "TNX_MOE_S2_FAST", .value = "0" },
        .{ .name = "TNX_MOE_EXPERT_PERSIST", .value = "0" },
        .{ .name = "TNX_MOE_S2_NO_ATOMIC", .value = "0" },
        .{ .name = "TNX_MOE_S2_SORTED", .value = "0" },
        .{ .name = "TNX_MOE_S2_SLOT_SCATTER", .value = "0" },
        .{ .name = "TNX_MOE_S2_BM", .value = "64" },
        .{ .name = "TNX_MOE_S2_BM_MIN_PAIRS", .value = "0" },
        .{ .name = "TNX_MOE_S2_BN", .value = "128" },
        .{ .name = "TNX_MOE_S2_NSG", .value = "8" },
        .{ .name = "TNX_MOE_S2_OT_ROWS", .value = "16" },
        .{ .name = "TNX_MOE_S2_OT_F16", .value = "0" },
        .{ .name = "TNX_MOE_S2_PAIR", .value = "1" },
        .{ .name = "TNX_MOE_S2_NREP", .value = "1" },
        .{ .name = "TNX_MOE_S2_TILEX", .value = "0" },
        .{ .name = "TNX_MOE_S2_COMPACT_SMEM", .value = "0" },
        .{ .name = "TNX_MOE_S2_KG2_OVERLAP", .value = "0" },
        .{ .name = "TNX_MOE_S2_DET5_NO_OVF_ZERO", .value = "0" },
    };
    var saved: [settings.len]SavedEnv = undefined;
    var saved_len: usize = 0;
    defer for (saved[0..saved_len]) |sv| sv.restore();
    for (settings, 0..) |setting, i| {
        saved[i] = try SavedEnv.save(setting.name);
        saved_len += 1;
        if (setenv(setting.name, setting.value, 1) != 0) return error.SetEnvFailed;
    }

    const m_rows = 65; // Each expert has a full BM=64 tile plus one live tail row.
    const n_exp = 8;
    const topk = 8;
    const inter = 512;
    const total_pairs = m_rows * topk;
    const ig = inter / 256;
    const cases = [_]struct { n_out: usize, overflow: bool }{
        .{ .n_out = 2048, .overflow = false },
        .{ .n_out = 260, .overflow = false }, // Four live columns in the last BN=128 tile.
        .{ .n_out = 260, .overflow = true },
        .{ .n_out = 2048, .overflow = true }, // 1064960 overflow records: exceeds DET5's log.
    };
    for (cases) |tc| {
        const act_q_buf = try alloc.alloc(i8, total_pairs * inter);
        defer alloc.free(act_q_buf);
        const act_s_buf = try alloc.alloc(f32, ig * total_pairs);
        defer alloc.free(act_s_buf);
        const w_buf = try alloc.alloc(i8, n_exp * tc.n_out * inter);
        defer alloc.free(w_buf);
        const ws_buf = try alloc.alloc(f32, n_exp * tc.n_out * ig);
        defer alloc.free(ws_buf);
        const ref_bits = try alloc.alloc(u32, m_rows * tc.n_out);
        defer alloc.free(ref_bits);
        var inds_buf: [total_pairs]u32 = undefined;
        const scores_buf: [total_pairs]f32 = @splat(0.125);

        // Powers-of-two scales and small integer dot products make every result exact.
        // Every row routes once to each expert; expert weights sum to 15, with alternating
        // output-column signs. Outputs must be nonzero, so silently dropping scatter fails.
        for (0..total_pairs) |pair| {
            inds_buf[pair] = @intCast(pair % topk);
        }
        @memset(act_s_buf, 0.0625);
        @memset(ws_buf, if (tc.overflow) 16.0 else 0.0625);
        for (0..n_exp) |expert| {
            for (0..tc.n_out) |col| {
                const magnitude: i8 = @intCast(1 + expert % 3);
                const value: i8 = if (col % 2 == 0) magnitude else -magnitude;
                @memset(w_buf[(expert * tc.n_out + col) * inter ..][0..inter], value);
            }
        }
        // Every overflow contribution has magnitude >= 64 and would emit one DET5 record.
        // Exercise explicit DET5 only within its capacity; default DET2 must handle both.
        const overflow_records = if (tc.overflow) total_pairs * tc.n_out else 0;
        const exceeds_det5_capacity = overflow_records > 262144;
        if (tc.overflow and tc.n_out == 2048) {
            try std.testing.expectEqual(@as(usize, 1064960), overflow_records);
            try std.testing.expect(exceeds_det5_capacity);
        }

        const act_s = mlx.mlx_array_new_data(act_s_buf.ptr, &[_]c_int{ ig, total_pairs }, 2, .float32);
        defer _ = mlx.mlx_array_free(act_s);
        const w_dn = mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ n_exp, @intCast(tc.n_out), inter }, 3, .int8);
        defer _ = mlx.mlx_array_free(w_dn);
        const ws_dn = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ n_exp, @intCast(tc.n_out), ig }, 3, .float32);
        defer _ = mlx.mlx_array_free(ws_dn);
        const inds = mlx.mlx_array_new_data(&inds_buf, &[_]c_int{total_pairs}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds);
        const scores = mlx.mlx_array_new_data(&scores_buf, &[_]c_int{ m_rows, topk }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores);
        var rt = try moeRouteTilesB256Bm(inds, total_pairs, n_exp, topk, 64, s);
        defer rt.deinit();
        try evalSlice(&[_]mlx.mlx_array{ act_s, w_dn, ws_dn, scores, rt.tiles, rt.count, rt.order });
        // Stage 2 consumes Stage 1 activations in routed order, not original token order.
        const routed_order = mlx.mlx_array_data_uint32(rt.order) orelse return error.NoHostData;
        for (0..total_pairs) |sorted_pair| {
            const orig_pair = routed_order[sorted_pair];
            try std.testing.expect(orig_pair < total_pairs);
            @memset(act_q_buf[sorted_pair * inter ..][0..inter], @intCast(1 + (orig_pair / topk) % 3));
        }
        const act_q = mlx.mlx_array_new_data(act_q_buf.ptr, &[_]c_int{ total_pairs, inter }, 2, .int8);
        defer _ = mlx.mlx_array_free(act_q);
        try evalSlice(&[_]mlx.mlx_array{act_q});

        // Separate evaluations force real repeat dispatches: staged DET2 reference, explicit
        // DIRECT DET5 twice (DET2 for the oversized case), then default DIRECT DET2 twice.
        // FAST=0 and DIRECT=1 select the MODE2 direct-scatter macro.
        for (0..5) |arm| {
            const explicit_det2 = arm == 0 or exceeds_det5_capacity;
            const expected_det: c_int = if (arm >= 3 or explicit_det2) 2 else 5;
            if (setenv("TNX_MOE_S2_DIRECT", if (arm == 0) "0" else "1", 1) != 0) return error.SetEnvFailed;
            if (arm >= 3) {
                if (unsetenv("TNX_MOE_S2_DET_I32") != 0) return error.SetEnvFailed;
            } else {
                if (setenv("TNX_MOE_S2_DET_I32", if (explicit_det2) "2" else "5", 1) != 0) return error.SetEnvFailed;
            }
            try std.testing.expectEqual(arm != 0, s2DirectScatterEnabled());
            try std.testing.expectEqual(expected_det, stage2DetMode());
            const y = try coopGemmStage2ScatterB256Bm(act_q, w_dn, act_s, ws_dn, rt.tiles, rt.count, rt.order, scores, total_pairs, rt.max_tiles, @intCast(tc.n_out), inter, m_rows, topk, .float32, 64, s);
            defer _ = mlx.mlx_array_free(y);
            try evalSlice(&[_]mlx.mlx_array{y});
            const got = mlx.mlx_array_data_float32(y) orelse return error.NoHostData;
            for (0..m_rows * tc.n_out) |idx| {
                const row = idx / tc.n_out;
                const col = idx % tc.n_out;
                const magnitude: f32 = (if (tc.overflow) @as(f32, 960.0) else 3.75) * @as(f32, @floatFromInt(1 + row % 3));
                const expected: f32 = if (col % 2 == 0) magnitude else -magnitude;
                const bits: u32 = @bitCast(got[idx]);
                const expected_bits: u32 = @bitCast(expected);
                if (bits != expected_bits or (arm != 0 and bits != ref_bits[idx])) {
                    std.debug.print("DIRECT DET5 N={d} overflow={} arm={d} row={d} col={d}: got={d} expected={d}\n", .{ tc.n_out, tc.overflow, arm, row, col, got[idx], expected });
                    return error.ParityTestFailed;
                }
                if (arm == 0) ref_bits[idx] = bits;
            }
        }
    }
    std.debug.print("gpu-nax hint8_moe_fused: DIRECT=1 explicit DET5/default DET2 exact parity and repeatability -> ok\n", .{});
}

test "gpu-nax: hint8_moe_fused DIRECT=1 DET5 regression" {
    try runDirectScatterDet5Regression(mlx.gpuStream());
}

/// Wave 7B MoE front-end & grouping GPU parity + 40L microbench helper at Qwen4 small-M (`M=64, K=2048, E=256, topk=8`):
///   1. `quantizeI8WithRot` vs separate `quantizeI8` + `rotateHint8` (exact 0-ULP parity on q, s, x_rot + 40L timing),
///   2. Small-M 1-TG router (`TNX_ROUTER_SMALLM_1TG=1`, MODE 50) vs `FUSED_MOE_MODE == 35` (exact top-8 index match,
///      score & sg_logit `max_abs <= 1e-4`, 0-ULP repeat exact, + 40L timing),
///   3. `moeGroupSmallM` with `TNX_MOE_GROUP_DESC=1` (`SORT_DESC=1`) (non-increasing counts, exact permutation of `0..pairs-1`,
///      every pair maps to its expert, 0-ULP repeat exact).
pub fn runWave7BMoeFrontendParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const root = @import("../root.zig");

    const sv_r1tg = try SavedEnv.save("TNX_ROUTER_SMALLM_1TG");
    defer sv_r1tg.restore();
    const sv_gdesc = try SavedEnv.save("TNX_MOE_GROUP_DESC");
    defer {
        sv_gdesc.restore();
        resetMoeGroupDescEnvForTest();
    }

    const m_rows: usize = 64;
    const k_dim: usize = 2048;
    const e_cnt: usize = 256;
    const topk: usize = 8;
    const total_pairs: usize = m_rows * topk;
    const nb_k: usize = @divExact(k_dim, 256);
    const fmt_k: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };

    const x_buf = try alloc.alloc(f32, m_rows * k_dim);
    defer alloc.free(x_buf);
    fillNormalBuf(x_buf, 0x7B01_0064, true);
    const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_f32);
    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, st));
    try evalSlice(&[_]mlx.mlx_array{x_bf});

    // ── 1. quantizeI8WithRot vs separate quantizeI8 + rotateHint8 ──
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |rot_dt| {
        var q_sep = try root.quantizeI8(x_bf, fmt_k, .x, st);
        defer q_sep.deinit();
        const r_sep = try root.rotateHint8(x_bf, 256, rot_dt, st);
        defer _ = mlx.mlx_array_free(r_sep);
        var q_fus = try root.quantizeI8WithRot(x_bf, fmt_k, .x, rot_dt, st);
        defer q_fus.deinit();
        try evalSlice(&[_]mlx.mlx_array{ q_sep.q, q_sep.s, r_sep, q_fus.q, q_fus.s, q_fus.x_rot });

        const fq_sep = try readInt8AsI32(q_sep.q, m_rows * k_dim, st);
        defer alloc.free(fq_sep);
        const fq_fus = try readInt8AsI32(q_fus.q, m_rows * k_dim, st);
        defer alloc.free(fq_fus);
        var q_mm: usize = 0;
        for (fq_sep, fq_fus) |a_q, b_q| {
            if (a_q != b_q) q_mm += 1;
        }
        const fs_sep = (mlx.mlx_array_data_float32(q_sep.s) orelse return error.NoHostData)[0 .. nb_k * m_rows];
        const fs_fus = (mlx.mlx_array_data_float32(q_fus.s) orelse return error.NoHostData)[0 .. nb_k * m_rows];
        var s_mm: usize = 0;
        for (fs_sep, fs_fus) |a_s, b_s| {
            if (@as(u32, @bitCast(a_s)) != @as(u32, @bitCast(b_s))) s_mm += 1;
        }
        var rot_mm: usize = 0;
        var rot_max_abs: f64 = 0.0;
        if (rot_dt == .bfloat16) {
            const rp_sep = (mlx.mlx_array_data_bfloat16(r_sep) orelse return error.NoHostData)[0 .. m_rows * k_dim];
            const rp_fus = (mlx.mlx_array_data_bfloat16(q_fus.x_rot) orelse return error.NoHostData)[0 .. m_rows * k_dim];
            for (rp_sep, rp_fus) |a_r, b_r| {
                if (a_r != b_r) rot_mm += 1;
            }
        } else {
            const rp_sep = (mlx.mlx_array_data_float32(r_sep) orelse return error.NoHostData)[0 .. m_rows * k_dim];
            const rp_fus = (mlx.mlx_array_data_float32(q_fus.x_rot) orelse return error.NoHostData)[0 .. m_rows * k_dim];
            for (rp_sep, rp_fus) |a_r, b_r| {
                if (@as(u32, @bitCast(a_r)) != @as(u32, @bitCast(b_r))) rot_mm += 1;
                rot_max_abs = @max(rot_max_abs, @abs(@as(f64, a_r) - @as(f64, b_r)));
            }
        }
        if (q_mm != 0 or s_mm != 0 or rot_mm != 0) {
            std.debug.print("Wave 7B quantizeI8WithRot ({s}): q_mm={d} s_mm={d} rot_mm={d} max_abs={e:.3} -> FAIL\n", .{ @tagName(rot_dt), q_mm, s_mm, rot_mm, rot_max_abs });
            return error.ParityTestFailed;
        }
    }

    // 40L timing at M=64: fused quantizeI8WithRot vs separate quantizeI8 + rotateHint8
    const bench_iters: usize = 40;
    {
        for (0..4) |_| {
            var q0 = try root.quantizeI8(x_bf, fmt_k, .x, st);
            defer q0.deinit();
            const r0 = try root.rotateHint8(x_bf, 256, .bfloat16, st);
            defer _ = mlx.mlx_array_free(r0);
            var q1 = try root.quantizeI8WithRot(x_bf, fmt_k, .x, .bfloat16, st);
            defer q1.deinit();
            try evalSlice(&[_]mlx.mlx_array{ q0.q, q0.s, r0, q1.q, q1.s, q1.x_rot });
        }
        try mlx.check(mlx.mlx_synchronize(st));

        const t_sep = nowNs();
        var sep_qs: [bench_iters]root.QuantI8 = undefined;
        var sep_rs: [bench_iters]mlx.mlx_array = undefined;
        var sep_ev: [bench_iters * 3]mlx.mlx_array = undefined;
        for (0..bench_iters) |bi| {
            sep_qs[bi] = try root.quantizeI8(x_bf, fmt_k, .x, st);
            sep_rs[bi] = try root.rotateHint8(x_bf, 256, .bfloat16, st);
            sep_ev[bi * 3 + 0] = sep_qs[bi].q;
            sep_ev[bi * 3 + 1] = sep_qs[bi].s;
            sep_ev[bi * 3 + 2] = sep_rs[bi];
        }
        try evalSlice(&sep_ev);
        try mlx.check(mlx.mlx_synchronize(st));
        const ms_sep_40l = @as(f64, @floatFromInt(nowNs() - t_sep)) / 1_000_000.0;
        for (0..bench_iters) |bi| {
            sep_qs[bi].deinit();
            _ = mlx.mlx_array_free(sep_rs[bi]);
        }

        const t_fus = nowNs();
        var fus_qs: [bench_iters]root.QuantI8WithRot = undefined;
        var fus_ev: [bench_iters * 3]mlx.mlx_array = undefined;
        for (0..bench_iters) |bi| {
            fus_qs[bi] = try root.quantizeI8WithRot(x_bf, fmt_k, .x, .bfloat16, st);
            fus_ev[bi * 3 + 0] = fus_qs[bi].q;
            fus_ev[bi * 3 + 1] = fus_qs[bi].s;
            fus_ev[bi * 3 + 2] = fus_qs[bi].x_rot;
        }
        try evalSlice(&fus_ev);
        try mlx.check(mlx.mlx_synchronize(st));
        const ms_fus_40l = @as(f64, @floatFromInt(nowNs() - t_fus)) / 1_000_000.0;
        for (0..bench_iters) |bi| fus_qs[bi].deinit();

        std.debug.print(
            "  [Wave7B] quantizeI8WithRot M=64 K=2048: 0-ULP exact (bf16+f32) | sep(quant+rot) 40L={d:.3}ms vs fused 40L={d:.3}ms (delta={d:.3}ms)\n",
            .{ ms_sep_40l, ms_fus_40l, ms_fus_40l - ms_sep_40l },
        );
    }

    // ── 2. Small-M 1-TG router (TNX_ROUTER_SMALLM_1TG=1, MODE 50) vs FUSED_MOE_MODE == 35 ──
    {
        const wr_buf = try alloc.alloc(f32, e_cnt * k_dim);
        defer alloc.free(wr_buf);
        const wsg_buf = try alloc.alloc(f32, k_dim);
        defer alloc.free(wsg_buf);
        fillNormalBuf(wr_buf, 0x7B02_0256, true);
        fillNormalBuf(wsg_buf, 0x7B02_0999, true);

        const wr_f32 = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(e_cnt), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wr_f32);
        var wr_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wr_bf);
        try mlx.check(mlx.mlx_astype(&wr_bf, wr_f32, .bfloat16, st));

        const wsg_f32 = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ 1, @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wsg_f32);
        var wsg_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsg_bf);
        try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f32, .bfloat16, st));

        var qx = try root.quantizeI8(x_bf, fmt_k, .x, st);
        defer qx.deinit();
        var qwr = try root.quantizeI8(wr_bf, fmt_k, .w, st);
        defer qwr.deinit();
        const wsg_rot_2d = try root.rotateHint8(wsg_bf, 256, .float32, st);
        defer _ = mlx.mlx_array_free(wsg_rot_2d);
        var wsg_rot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsg_rot);
        try mlx.check(mlx.mlx_reshape(&wsg_rot, wsg_rot_2d, &[_]c_int{@intCast(k_dim)}, 1, st));
        try evalSlice(&[_]mlx.mlx_array{ qx.q, qx.s, qwr.q, qwr.s, wsg_rot });

        if (setenv("TNX_ROUTER_SMALLM_1TG", "0", 1) != 0) return error.SetEnvFailed;
        var r_m35 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
        defer r_m35.deinit();

        if (setenv("TNX_ROUTER_SMALLM_1TG", "1", 1) != 0) return error.SetEnvFailed;
        var r_m50_a = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
        defer r_m50_a.deinit();
        var r_m50_b = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
        defer r_m50_b.deinit();
        try evalSlice(&[_]mlx.mlx_array{
            r_m35.inds_u32, r_m35.scores, r_m35.sg_logit,
            r_m50_a.inds_u32, r_m50_a.scores, r_m50_a.sg_logit,
            r_m50_b.inds_u32, r_m50_b.scores, r_m50_b.sg_logit,
        });

        const ind35 = (mlx.mlx_array_data_uint32(r_m35.inds_u32) orelse return error.NoHostData)[0..total_pairs];
        const i50a = (mlx.mlx_array_data_uint32(r_m50_a.inds_u32) orelse return error.NoHostData)[0..total_pairs];
        const i50b = (mlx.mlx_array_data_uint32(r_m50_b.inds_u32) orelse return error.NoHostData)[0..total_pairs];
        const sc35 = (mlx.mlx_array_data_float32(r_m35.scores) orelse return error.NoHostData)[0..total_pairs];
        const sc50a = (mlx.mlx_array_data_float32(r_m50_a.scores) orelse return error.NoHostData)[0..total_pairs];
        const sc50b = (mlx.mlx_array_data_float32(r_m50_b.scores) orelse return error.NoHostData)[0..total_pairs];
        const sg35 = (mlx.mlx_array_data_float32(r_m35.sg_logit) orelse return error.NoHostData)[0..m_rows];
        const sg50a = (mlx.mlx_array_data_float32(r_m50_a.sg_logit) orelse return error.NoHostData)[0..m_rows];
        const sg50b = (mlx.mlx_array_data_float32(r_m50_b.sg_logit) orelse return error.NoHostData)[0..m_rows];

        var idx_mm: usize = 0;
        var rep_mm: usize = 0;
        var sc_max_abs: f64 = 0.0;
        var sg_max_abs: f64 = 0.0;
        for (0..total_pairs) |p_idx| {
            if (ind35[p_idx] != i50a[p_idx]) idx_mm += 1;
            if (i50a[p_idx] != i50b[p_idx]) rep_mm += 1;
            if (@as(u32, @bitCast(sc50a[p_idx])) != @as(u32, @bitCast(sc50b[p_idx]))) rep_mm += 1;
            sc_max_abs = @max(sc_max_abs, @abs(@as(f64, sc35[p_idx]) - @as(f64, sc50a[p_idx])));
        }
        for (0..m_rows) |m_idx| {
            if (@as(u32, @bitCast(sg50a[m_idx])) != @as(u32, @bitCast(sg50b[m_idx]))) rep_mm += 1;
            sg_max_abs = @max(sg_max_abs, @abs(@as(f64, sg35[m_idx]) - @as(f64, sg50a[m_idx])));
        }
        if (idx_mm != 0 or rep_mm != 0 or sc_max_abs > 1e-4 or sg_max_abs > 1e-4) {
            std.debug.print(
                "Wave 7B Router SmallM 1TG: idx_mm={d} rep_mm={d} sc_max={e:.3} sg_max={e:.3} -> FAIL\n",
                .{ idx_mm, rep_mm, sc_max_abs, sg_max_abs },
            );
            return error.ParityTestFailed;
        }

        // 40L timing at M=64 (bf16 output, matching live path)
        if (setenv("TNX_ROUTER_SMALLM_1TG", "0", 1) != 0) return error.SetEnvFailed;
        for (0..4) |_| {
            var w0 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
            defer w0.deinit();
            try evalSlice(&[_]mlx.mlx_array{ w0.inds_u32, w0.scores, w0.sg_logit });
        }
        try mlx.check(mlx.mlx_synchronize(st));
        const t_m35 = nowNs();
        var m35_outs: [bench_iters]RouterTopKGateOut = undefined;
        var m35_ev: [bench_iters * 3]mlx.mlx_array = undefined;
        for (0..bench_iters) |bi| {
            m35_outs[bi] = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
            m35_ev[bi * 3 + 0] = m35_outs[bi].inds_u32;
            m35_ev[bi * 3 + 1] = m35_outs[bi].scores;
            m35_ev[bi * 3 + 2] = m35_outs[bi].sg_logit;
        }
        try evalSlice(&m35_ev);
        try mlx.check(mlx.mlx_synchronize(st));
        const ms_m35_40l = @as(f64, @floatFromInt(nowNs() - t_m35)) / 1_000_000.0;
        for (0..bench_iters) |bi| m35_outs[bi].deinit();

        if (setenv("TNX_ROUTER_SMALLM_1TG", "1", 1) != 0) return error.SetEnvFailed;
        for (0..4) |_| {
            var w1 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
            defer w1.deinit();
            try evalSlice(&[_]mlx.mlx_array{ w1.inds_u32, w1.scores, w1.sg_logit });
        }
        try mlx.check(mlx.mlx_synchronize(st));
        const t_m50 = nowNs();
        var m50_outs: [bench_iters]RouterTopKGateOut = undefined;
        var m50_ev: [bench_iters * 3]mlx.mlx_array = undefined;
        for (0..bench_iters) |bi| {
            m50_outs[bi] = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
            m50_ev[bi * 3 + 0] = m50_outs[bi].inds_u32;
            m50_ev[bi * 3 + 1] = m50_outs[bi].scores;
            m50_ev[bi * 3 + 2] = m50_outs[bi].sg_logit;
        }
        try evalSlice(&m50_ev);
        try mlx.check(mlx.mlx_synchronize(st));
        const ms_m50_40l = @as(f64, @floatFromInt(nowNs() - t_m50)) / 1_000_000.0;
        for (0..bench_iters) |bi| m50_outs[bi].deinit();

        std.debug.print(
            "  [Wave7B] Router SmallM 1TG M=64 E=256 K=2048: idx_mm=0 rep_mm=0 sc_max={e:.2} sg_max={e:.2} | MODE35 40L={d:.3}ms vs MODE50(64-TG) 40L={d:.3}ms (delta={d:.3}ms)\n",
            .{ sc_max_abs, sg_max_abs, ms_m35_40l, ms_m50_40l, ms_m50_40l - ms_m35_40l },
        );
    }

    // ── 3. moeGroupSmallM with SORT_DESC=1 (TNX_MOE_GROUP_DESC=1) ──
    {
        var inds_buf: [total_pairs]u32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x7B03_1234);
        const rng = prng.random();
        // Skewed Zipf-like expert assignment to test heavy-tail descending ordering
        for (0..total_pairs) |p_idx| {
            const u_r = rng.float(f64);
            const ex_pick: u32 = if (u_r < 0.25)
                @intCast(rng.intRangeLessThan(usize, 0, 8))
            else if (u_r < 0.60)
                @intCast(rng.intRangeLessThan(usize, 8, 64))
            else
                @intCast(rng.intRangeLessThan(usize, 64, e_cnt));
            inds_buf[p_idx] = ex_pick;
        }
        const inds_arr = mlx.mlx_array_new_data(&inds_buf, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);

        if (setenv("TNX_MOE_GROUP_DESC", "1", 1) != 0) return error.SetEnvFailed;
        resetMoeGroupDescEnvForTest();
        try std.testing.expect(moeGroupDescEnabled());

        var g_a = try moeGroupSmallM(inds_arr, @intCast(total_pairs), @intCast(e_cnt), st);
        defer g_a.deinit();
        var g_b = try moeGroupSmallM(inds_arr, @intCast(total_pairs), @intCast(e_cnt), st);
        defer g_b.deinit();
        try evalSlice(&[_]mlx.mlx_array{
            g_a.active_exp, g_a.exp_off, g_a.num_active, g_a.sorted_pair,
            g_b.active_exp, g_b.exp_off, g_b.num_active, g_b.sorted_pair,
        });

        const na_a = (mlx.mlx_array_data_uint32(g_a.num_active) orelse return error.NoHostData)[0];
        const na_b = (mlx.mlx_array_data_uint32(g_b.num_active) orelse return error.NoHostData)[0];
        if (na_a == 0 or na_a > e_cnt or na_a != na_b) {
            std.debug.print("Wave 7B moeGroupSmallM SORT_DESC: bad num_active a={d} b={d} -> FAIL\n", .{ na_a, na_b });
            return error.ParityTestFailed;
        }
        const ae_a = (mlx.mlx_array_data_uint32(g_a.active_exp) orelse return error.NoHostData)[0..na_a];
        const ae_b = (mlx.mlx_array_data_uint32(g_b.active_exp) orelse return error.NoHostData)[0..na_b];
        const eo_a = (mlx.mlx_array_data_uint32(g_a.exp_off) orelse return error.NoHostData)[0 .. na_a + 1];
        const eo_b = (mlx.mlx_array_data_uint32(g_b.exp_off) orelse return error.NoHostData)[0 .. na_b + 1];
        const sp_a = (mlx.mlx_array_data_uint32(g_a.sorted_pair) orelse return error.NoHostData)[0..total_pairs];
        const sp_b = (mlx.mlx_array_data_uint32(g_b.sorted_pair) orelse return error.NoHostData)[0..total_pairs];

        var prev_cnt: u32 = std.math.maxInt(u32);
        var seen: [total_pairs]u8 = @splat(0);
        if (eo_a[0] != 0 or eo_a[na_a] != total_pairs) return error.ParityTestFailed;
        for (0..na_a) |u_idx| {
            if (ae_a[u_idx] != ae_b[u_idx] or eo_a[u_idx] != eo_b[u_idx]) return error.ParityTestFailed;
            const lo = eo_a[u_idx];
            const hi = eo_a[u_idx + 1];
            if (hi <= lo or hi > total_pairs) return error.ParityTestFailed;
            const cnt_u = hi - lo;
            if (cnt_u > prev_cnt) {
                std.debug.print("Wave 7B moeGroupSmallM SORT_DESC: non-monotonic cnt[{d}]={d} > prev={d} -> FAIL\n", .{ u_idx, cnt_u, prev_cnt });
                return error.ParityTestFailed;
            }
            prev_cnt = cnt_u;
            const ex_u = ae_a[u_idx];
            for (lo..hi) |pos| {
                const pair_id = sp_a[pos];
                if (pair_id >= total_pairs or inds_buf[pair_id] != ex_u) return error.ParityTestFailed;
                if (sp_a[pos] != sp_b[pos]) return error.ParityTestFailed;
                seen[pair_id] += 1;
            }
        }
        if (eo_a[na_a] != eo_b[na_b]) return error.ParityTestFailed;
        for (seen) |v_s| {
            if (v_s != 1) return error.ParityTestFailed;
        }
        const max_c = eo_a[1] - eo_a[0];
        const min_c = eo_a[na_a] - eo_a[na_a - 1];
        std.debug.print(
            "  [Wave7B] moeGroupSmallM SORT_DESC M=64 pairs=512: n_active={d} max_cnt={d} min_cnt={d} perm=exact repeat=0-ULP -> ok\n",
            .{ na_a, max_c, min_c },
        );
    }

    std.debug.print("gpu-nax hint8_moe_fused: Wave 7B MoE frontend & grouping parity -> ok\n", .{});
}

test "gpu-nax: hint8_moe_fused Wave 7B MoE frontend parity" {
    try runWave7BMoeFrontendParity(mlx.gpuStream());
}

/// Wave 8B NAX Split-N Router & Coalesced MoE-Sum GPU parity + 40L microbench at Qwen4 small-M (`M=64, K=2048, E=256, topk=8`):
///   1. `moeGroupSmallMWithInv` + `moeSumTopKWithSharedInv` / `moeSumTopKInv` 0-ULP bit-exact parity vs
///      `moeSumTopKWithShared` / `moeSumTopK` at `M=64` under Zipf skewed routing (`SORT_DESC=0` and `SORT_DESC=1`),
///   2. `TNX_ROUTER_NAX_SPLITN=1` (`BN=64`, 8 NAX TGs) and `=2` (`BN=32`, 16 NAX TGs) vs `FUSED_MOE_MODE == 35`:
///      0 top-8 index mismatches, `scores`/`sg_logit` `max_abs <= 1e-4`, 0-ULP repeat exact (at `M=64` and `M=48`),
///      plus 40L warm timing at `M=64`: `MODE35` vs `SPLITN=1 (BN=64)` vs `SPLITN=2 (BN=32)`.
pub fn runWave8BRouterSplitNParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const root = @import("../root.zig");

    const sv_splitn = try SavedEnv.save("TNX_ROUTER_NAX_SPLITN");
    defer sv_splitn.restore();
    const sv_r1tg = try SavedEnv.save("TNX_ROUTER_SMALLM_1TG");
    defer sv_r1tg.restore();
    const sv_gdesc = try SavedEnv.save("TNX_MOE_GROUP_DESC");
    defer {
        sv_gdesc.restore();
        resetMoeGroupDescEnvForTest();
    }

    const m_rows: usize = 64;
    const k_dim: usize = 2048;
    const e_cnt: usize = 256;
    const topk: usize = 8;
    const total_pairs: usize = m_rows * topk;
    const fmt_k: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };

    // ── 1. moeGroupSmallMWithInv + moeSumTopKWithSharedInv / moeSumTopKInv (0-ULP exact, Zipf skewed) ──
    {
        var inds_buf: [total_pairs]u32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x8B01_2048);
        const rng = prng.random();
        for (0..total_pairs) |p_idx| {
            const u_r = rng.float(f64);
            const ex_pick: u32 = if (u_r < 0.25)
                @intCast(rng.intRangeLessThan(usize, 0, 8))
            else if (u_r < 0.60)
                @intCast(rng.intRangeLessThan(usize, 8, 64))
            else
                @intCast(rng.intRangeLessThan(usize, 64, e_cnt));
            inds_buf[p_idx] = ex_pick;
        }
        const inds_arr = mlx.mlx_array_new_data(&inds_buf, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);

        const y2_uns_buf = try alloc.alloc(f32, total_pairs * k_dim);
        defer alloc.free(y2_uns_buf);
        const y2_srt_buf = try alloc.alloc(f32, total_pairs * k_dim);
        defer alloc.free(y2_srt_buf);
        const sh_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(sh_buf);
        const gt_buf = try alloc.alloc(f32, m_rows);
        defer alloc.free(gt_buf);
        fillNormalBuf(y2_uns_buf, 0x8B02_0512, true);
        fillNormalBuf(sh_buf, 0x8B03_0064, true);
        fillNormalBuf(gt_buf, 0x8B04_0001, true);

        const y2_uns_f32 = mlx.mlx_array_new_data(y2_uns_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(y2_uns_f32);
        var y2_uns_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y2_uns_bf);
        try mlx.check(mlx.mlx_astype(&y2_uns_bf, y2_uns_f32, .bfloat16, st));

        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        var sh_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sh_bf);
        try mlx.check(mlx.mlx_astype(&sh_bf, sh_f32, .bfloat16, st));

        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(m_rows)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        var gt_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gt_bf);
        try mlx.check(mlx.mlx_astype(&gt_bf, gt_f32, .bfloat16, st));
        try evalSlice(&[_]mlx.mlx_array{ y2_uns_bf, sh_bf, gt_bf });

        for ([_]bool{ false, true }) |use_desc| {
            if (setenv("TNX_MOE_GROUP_DESC", if (use_desc) "1" else "0", 1) != 0) return error.SetEnvFailed;
            resetMoeGroupDescEnvForTest();

            var g_a = try moeGroupSmallMWithInv(inds_arr, @intCast(total_pairs), @intCast(e_cnt), st);
            defer g_a.deinit();
            var g_b = try moeGroupSmallMWithInv(inds_arr, @intCast(total_pairs), @intCast(e_cnt), st);
            defer g_b.deinit();
            if (g_a.inv_pair.ctx == null or g_b.inv_pair.ctx == null) return error.ParityTestFailed;
            try evalSlice(&[_]mlx.mlx_array{
                g_a.active_exp, g_a.exp_off, g_a.num_active, g_a.sorted_pair, g_a.inv_pair,
                g_b.active_exp, g_b.exp_off, g_b.num_active, g_b.sorted_pair, g_b.inv_pair,
            });

            const sp_a = (mlx.mlx_array_data_uint32(g_a.sorted_pair) orelse return error.NoHostData)[0..total_pairs];
            const inv_a = (mlx.mlx_array_data_uint32(g_a.inv_pair) orelse return error.NoHostData)[0..total_pairs];
            const sp_b = (mlx.mlx_array_data_uint32(g_b.sorted_pair) orelse return error.NoHostData)[0..total_pairs];
            const inv_b = (mlx.mlx_array_data_uint32(g_b.inv_pair) orelse return error.NoHostData)[0..total_pairs];

            for (0..total_pairs) |ps| {
                const orig_p = sp_a[ps];
                if (orig_p >= total_pairs or inv_a[orig_p] != @as(u32, @intCast(ps))) {
                    std.debug.print("Wave 8B moeGroupSmallMWithInv (desc={any}): bad inverse at ps={d} orig={d}\n", .{ use_desc, ps, orig_p });
                    return error.ParityTestFailed;
                }
                if (use_desc and (sp_a[ps] != sp_b[ps] or inv_a[ps] != inv_b[ps])) {
                    std.debug.print("Wave 8B moeGroupSmallMWithInv (desc=true): repeat mismatch at ps={d}\n", .{ps});
                    return error.ParityTestFailed;
                }
                const dst_off = ps * k_dim;
                const src_off = @as(usize, orig_p) * k_dim;
                @memcpy(y2_srt_buf[dst_off .. dst_off + k_dim], y2_uns_buf[src_off .. src_off + k_dim]);
            }

            const y2_srt_f32 = mlx.mlx_array_new_data(y2_srt_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(k_dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(y2_srt_f32);
            var y2_srt_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y2_srt_bf);
            try mlx.check(mlx.mlx_astype(&y2_srt_bf, y2_srt_f32, .bfloat16, st));

            for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |out_dt| {
                const ref_sh = try moeSumTopKWithShared(y2_uns_bf, sh_bf, gt_bf, @intCast(m_rows), @intCast(k_dim), @intCast(topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_sh);
                const got_sh_a = try moeSumTopKWithSharedInv(y2_srt_bf, g_a.inv_pair, sh_bf, gt_bf, @intCast(m_rows), @intCast(k_dim), @intCast(topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_sh_a);
                const got_sh_b = try moeSumTopKWithSharedInv(y2_srt_bf, g_a.inv_pair, sh_bf, gt_bf, @intCast(m_rows), @intCast(k_dim), @intCast(topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_sh_b);

                const ref_pl = try moeSumTopK(y2_uns_bf, @intCast(m_rows), @intCast(k_dim), @intCast(topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_pl);
                const got_pl = try moeSumTopKInv(y2_srt_bf, g_a.inv_pair, @intCast(m_rows), @intCast(k_dim), @intCast(topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_pl);

                try evalSlice(&[_]mlx.mlx_array{ ref_sh, got_sh_a, got_sh_b, ref_pl, got_pl });

                const n_el = m_rows * k_dim;
                var sh_mm: usize = 0;
                var sh_rep_mm: usize = 0;
                var pl_mm: usize = 0;
                if (out_dt == .bfloat16) {
                    const p_rsh = (mlx.mlx_array_data_bfloat16(ref_sh) orelse return error.NoHostData)[0..n_el];
                    const p_gsha = (mlx.mlx_array_data_bfloat16(got_sh_a) orelse return error.NoHostData)[0..n_el];
                    const p_gshb = (mlx.mlx_array_data_bfloat16(got_sh_b) orelse return error.NoHostData)[0..n_el];
                    const p_rpl = (mlx.mlx_array_data_bfloat16(ref_pl) orelse return error.NoHostData)[0..n_el];
                    const p_gpl = (mlx.mlx_array_data_bfloat16(got_pl) orelse return error.NoHostData)[0..n_el];
                    for (0..n_el) |ei| {
                        if (p_rsh[ei] != p_gsha[ei]) sh_mm += 1;
                        if (p_gsha[ei] != p_gshb[ei]) sh_rep_mm += 1;
                        if (p_rpl[ei] != p_gpl[ei]) pl_mm += 1;
                    }
                } else {
                    const p_rsh = (mlx.mlx_array_data_float32(ref_sh) orelse return error.NoHostData)[0..n_el];
                    const p_gsha = (mlx.mlx_array_data_float32(got_sh_a) orelse return error.NoHostData)[0..n_el];
                    const p_gshb = (mlx.mlx_array_data_float32(got_sh_b) orelse return error.NoHostData)[0..n_el];
                    const p_rpl = (mlx.mlx_array_data_float32(ref_pl) orelse return error.NoHostData)[0..n_el];
                    const p_gpl = (mlx.mlx_array_data_float32(got_pl) orelse return error.NoHostData)[0..n_el];
                    for (0..n_el) |ei| {
                        if (@as(u32, @bitCast(p_rsh[ei])) != @as(u32, @bitCast(p_gsha[ei]))) sh_mm += 1;
                        if (@as(u32, @bitCast(p_gsha[ei])) != @as(u32, @bitCast(p_gshb[ei]))) sh_rep_mm += 1;
                        if (@as(u32, @bitCast(p_rpl[ei])) != @as(u32, @bitCast(p_gpl[ei]))) pl_mm += 1;
                    }
                }
                if (sh_mm != 0 or sh_rep_mm != 0 or pl_mm != 0) {
                    std.debug.print(
                        "Wave 8B moeSumTopK*Inv (desc={any}, dt={s}): sh_mm={d} sh_rep_mm={d} pl_mm={d} -> FAIL\n",
                        .{ use_desc, @tagName(out_dt), sh_mm, sh_rep_mm, pl_mm },
                    );
                    return error.ParityTestFailed;
                }
            }
        }
        std.debug.print(
            "  [Wave8B] moeGroupSmallMWithInv + moeSumTopK[WithShared]Inv M=64 K=2048 (Zipf, desc=0/1, bf16+f32): 0-ULP bit-exact -> ok\n",
            .{},
        );
    }

    // ── 2. NAX Split-N Router (MODE 51 + 52): SPLITN=1 (BN=64, 8 TGs) & SPLITN=2 (BN=32, 16 TGs) vs MODE 35 ──
    {
        if (setenv("TNX_ROUTER_SMALLM_1TG", "0", 1) != 0) return error.SetEnvFailed;

        const wr_buf = try alloc.alloc(f32, e_cnt * k_dim);
        defer alloc.free(wr_buf);
        const wsg_buf = try alloc.alloc(f32, k_dim);
        defer alloc.free(wsg_buf);
        fillNormalBuf(wr_buf, 0x8B05_0256, true);
        fillNormalBuf(wsg_buf, 0x8B05_0999, true);

        const wr_f32 = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(e_cnt), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wr_f32);
        var wr_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wr_bf);
        try mlx.check(mlx.mlx_astype(&wr_bf, wr_f32, .bfloat16, st));

        const wsg_f32 = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ 1, @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(wsg_f32);
        var wsg_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsg_bf);
        try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f32, .bfloat16, st));

        var qwr = try root.quantizeI8(wr_bf, fmt_k, .w, st);
        defer qwr.deinit();
        const wsg_rot_2d = try root.rotateHint8(wsg_bf, 256, .float32, st);
        defer _ = mlx.mlx_array_free(wsg_rot_2d);
        var wsg_rot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wsg_rot);
        try mlx.check(mlx.mlx_reshape(&wsg_rot, wsg_rot_2d, &[_]c_int{@intCast(k_dim)}, 1, st));
        try evalSlice(&[_]mlx.mlx_array{ qwr.q, qwr.s, wsg_rot });

        // Parity at M=48 (partial BM=32 tail) and M=64 (full B=16 W=4 shape)
        for ([_]usize{ 48, 64 }) |m_test| {
            const pairs_t = m_test * topk;
            const x_buf = try alloc.alloc(f32, m_test * k_dim);
            defer alloc.free(x_buf);
            fillNormalBuf(x_buf, 0x8B06_0000 +% @as(u64, @intCast(m_test)), true);
            const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_test), @intCast(k_dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(x_f32);
            var x_bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_bf);
            try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, st));
            var qx = try root.quantizeI8(x_bf, fmt_k, .x, st);
            defer qx.deinit();
            try evalSlice(&[_]mlx.mlx_array{ qx.q, qx.s });

            if (setenv("TNX_ROUTER_NAX_SPLITN", "0", 1) != 0) return error.SetEnvFailed;
            var r_m35 = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
            defer r_m35.deinit();
            try evalSlice(&[_]mlx.mlx_array{ r_m35.inds_u32, r_m35.scores, r_m35.sg_logit });
            const ind35 = (mlx.mlx_array_data_uint32(r_m35.inds_u32) orelse return error.NoHostData)[0..pairs_t];
            const sc35 = (mlx.mlx_array_data_float32(r_m35.scores) orelse return error.NoHostData)[0..pairs_t];
            const sg35 = (mlx.mlx_array_data_float32(r_m35.sg_logit) orelse return error.NoHostData)[0..m_test];

            for ([_][*:0]const u8{ "1", "2" }) |sn_str| {
                if (setenv("TNX_ROUTER_NAX_SPLITN", sn_str, 1) != 0) return error.SetEnvFailed;
                var r_a = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
                defer r_a.deinit();
                var r_b = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
                defer r_b.deinit();
                try evalSlice(&[_]mlx.mlx_array{
                    r_a.inds_u32, r_a.scores, r_a.sg_logit,
                    r_b.inds_u32, r_b.scores, r_b.sg_logit,
                });

                const ia = (mlx.mlx_array_data_uint32(r_a.inds_u32) orelse return error.NoHostData)[0..pairs_t];
                const ib = (mlx.mlx_array_data_uint32(r_b.inds_u32) orelse return error.NoHostData)[0..pairs_t];
                const sca = (mlx.mlx_array_data_float32(r_a.scores) orelse return error.NoHostData)[0..pairs_t];
                const scb = (mlx.mlx_array_data_float32(r_b.scores) orelse return error.NoHostData)[0..pairs_t];
                const sga = (mlx.mlx_array_data_float32(r_a.sg_logit) orelse return error.NoHostData)[0..m_test];
                const sgb = (mlx.mlx_array_data_float32(r_b.sg_logit) orelse return error.NoHostData)[0..m_test];

                var idx_mm: usize = 0;
                var rep_mm: usize = 0;
                var sc_max_abs: f64 = 0.0;
                var sg_max_abs: f64 = 0.0;
                for (0..pairs_t) |p_idx| {
                    if (ind35[p_idx] != ia[p_idx]) idx_mm += 1;
                    if (ia[p_idx] != ib[p_idx]) rep_mm += 1;
                    if (@as(u32, @bitCast(sca[p_idx])) != @as(u32, @bitCast(scb[p_idx]))) rep_mm += 1;
                    sc_max_abs = @max(sc_max_abs, @abs(@as(f64, sc35[p_idx]) - @as(f64, sca[p_idx])));
                }
                for (0..m_test) |m_idx| {
                    if (@as(u32, @bitCast(sga[m_idx])) != @as(u32, @bitCast(sgb[m_idx]))) rep_mm += 1;
                    sg_max_abs = @max(sg_max_abs, @abs(@as(f64, sg35[m_idx]) - @as(f64, sga[m_idx])));
                }
                if (idx_mm != 0 or rep_mm != 0 or sc_max_abs > 1e-4 or sg_max_abs > 1e-4) {
                    std.debug.print(
                        "Wave 8B Router NAX SPLITN={s} M={d}: idx_mm={d} rep_mm={d} sc_max={e:.3} sg_max={e:.3} -> FAIL\n",
                        .{ std.mem.span(sn_str), m_test, idx_mm, rep_mm, sc_max_abs, sg_max_abs },
                    );
                    return error.ParityTestFailed;
                }
                std.debug.print(
                    "  [Wave8B] Router NAX SPLITN={s} M={d}: idx_mm=0 rep_mm=0 sc_max={e:.2} sg_max={e:.2} -> ok\n",
                    .{ std.mem.span(sn_str), m_test, sc_max_abs, sg_max_abs },
                );
            }
        }

        // 40L warm timing at M=64 (bf16 output, matching live path)
        const bench_iters: usize = 40;
        const xb_buf = try alloc.alloc(f32, m_rows * k_dim);
        defer alloc.free(xb_buf);
        fillNormalBuf(xb_buf, 0x8B07_0064, true);
        const xb_f32 = mlx.mlx_array_new_data(xb_buf.ptr, &[_]c_int{ @intCast(m_rows), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xb_f32);
        var xb_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb_bf);
        try mlx.check(mlx.mlx_astype(&xb_bf, xb_f32, .bfloat16, st));
        var qxb = try root.quantizeI8(xb_bf, fmt_k, .x, st);
        defer qxb.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qxb.q, qxb.s });

        var ms_arms: [3]f64 = .{ 0.0, 0.0, 0.0 };
        const sn_vals = [_][*:0]const u8{ "0", "1", "2" };
        for (sn_vals, 0..) |sv_val, arm_i| {
            if (setenv("TNX_ROUTER_NAX_SPLITN", sv_val, 1) != 0) return error.SetEnvFailed;
            for (0..4) |_| {
                var w0 = try moeRouterTopKGatePrefillI8(qxb.q, qxb.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
                defer w0.deinit();
                try evalSlice(&[_]mlx.mlx_array{ w0.inds_u32, w0.scores, w0.sg_logit });
            }
            try mlx.check(mlx.mlx_synchronize(st));
            const t_arm = nowNs();
            var outs_arm: [bench_iters]RouterTopKGateOut = undefined;
            var ev_arm: [bench_iters * 3]mlx.mlx_array = undefined;
            for (0..bench_iters) |bi| {
                outs_arm[bi] = try moeRouterTopKGatePrefillI8(qxb.q, qxb.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
                ev_arm[bi * 3 + 0] = outs_arm[bi].inds_u32;
                ev_arm[bi * 3 + 1] = outs_arm[bi].scores;
                ev_arm[bi * 3 + 2] = outs_arm[bi].sg_logit;
            }
            try evalSlice(&ev_arm);
            try mlx.check(mlx.mlx_synchronize(st));
            ms_arms[arm_i] = @as(f64, @floatFromInt(nowNs() - t_arm)) / 1_000_000.0;
            for (0..bench_iters) |bi| outs_arm[bi].deinit();
        }

        std.debug.print(
            "  [Wave8B] Router 40L warm M=64 E=256 K=2048: MODE35={d:.3}ms | SPLITN=1(BN=64,8TG)={d:.3}ms (delta={d:.3}ms) | SPLITN=2(BN=32,16TG)={d:.3}ms (delta={d:.3}ms)\n",
            .{
                ms_arms[0],
                ms_arms[1],
                ms_arms[1] - ms_arms[0],
                ms_arms[2],
                ms_arms[2] - ms_arms[0],
            },
        );
    }

    std.debug.print("gpu-nax hint8_moe_fused: Wave 8B NAX Split-N Router & InvPair parity -> ok\n", .{});
}

test "gpu-nax: hint8_moe_fused Wave 8B Router Split-N & InvPair parity" {
    try runWave8BRouterSplitNParity(mlx.gpuStream());
}

/// Wave 10B Split-K Router (`FUSED_MOE_MODE == 51` + `MODE 52` fixed-order fold) GPU parity & 40L async bench:
///   - Verifies parity (0 idx mismatches, `scores`/`sg_logit` `max_abs < 1e-4`, 4x 0-ULP repeat) across
///     `M in {16, 32, 64, 128, 256}` for `SK=4` and `SK=8` vs `SK=1` (`TNX_ROUTER_NAX_SPLITN=2`),
///     plus `allow_splitn=false` isolation.
///   - Runs 40-layer pipelined async GPU benchmark at `M in {64, 128, 256}` (`MODE35` vs `SK=1` vs `SK=4` vs `SK=8`).
pub fn runWave10RouterSplitKParity(st: mlx.mlx_stream) !void {
    if (!mlx.streamIsGpu(st) or !sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    const alloc = std.heap.c_allocator;
    const root = @import("../root.zig");

    const sv_splitn = try SavedEnv.save("TNX_ROUTER_NAX_SPLITN");
    defer sv_splitn.restore();
    const sv_splitk = try SavedEnv.save("TNX_ROUTER_NAX_SPLITK");
    defer sv_splitk.restore();
    const sv_r1tg = try SavedEnv.save("TNX_ROUTER_SMALLM_1TG");
    defer sv_r1tg.restore();

    if (setenv("TNX_ROUTER_SMALLM_1TG", "0", 1) != 0) return error.SetEnvFailed;

    const k_dim: usize = 2048;
    const e_cnt: usize = 256;
    const topk: usize = 8;
    const fmt_k: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };

    const wr_buf = try alloc.alloc(f32, e_cnt * k_dim);
    defer alloc.free(wr_buf);
    const wsg_buf = try alloc.alloc(f32, k_dim);
    defer alloc.free(wsg_buf);
    fillNormalBuf(wr_buf, 0x10B0_0256, true);
    fillNormalBuf(wsg_buf, 0x10B0_0999, true);

    const wr_f32 = mlx.mlx_array_new_data(wr_buf.ptr, &[_]c_int{ @intCast(e_cnt), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wr_f32);
    var wr_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wr_bf);
    try mlx.check(mlx.mlx_astype(&wr_bf, wr_f32, .bfloat16, st));

    const wsg_f32 = mlx.mlx_array_new_data(wsg_buf.ptr, &[_]c_int{ 1, @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(wsg_f32);
    var wsg_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_bf);
    try mlx.check(mlx.mlx_astype(&wsg_bf, wsg_f32, .bfloat16, st));

    var qwr = try root.quantizeI8(wr_bf, fmt_k, .w, st);
    defer qwr.deinit();
    const wsg_rot_2d = try root.rotateHint8(wsg_bf, 256, .float32, st);
    defer _ = mlx.mlx_array_free(wsg_rot_2d);
    var wsg_rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsg_rot);
    try mlx.check(mlx.mlx_reshape(&wsg_rot, wsg_rot_2d, &[_]c_int{@intCast(k_dim)}, 1, st));
    try evalSlice(&[_]mlx.mlx_array{ qwr.q, qwr.s, wsg_rot });

    // 1. Parity + 4x 0-ULP repeat across M in {16, 32, 64, 128, 256} for SK=4 and SK=8 vs SK=1 (SPLITN=2)
    for ([_]usize{ 16, 32, 64, 128, 256 }) |m_test| {
        const pairs_t = m_test * topk;
        const x_buf = try alloc.alloc(f32, m_test * k_dim);
        defer alloc.free(x_buf);
        fillNormalBuf(x_buf, 0x10B1_0000 +% @as(u64, @intCast(m_test)), true);
        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_test), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf);
        try mlx.check(mlx.mlx_astype(&x_bf, x_f32, .bfloat16, st));
        var qx = try root.quantizeI8(x_bf, fmt_k, .x, st);
        defer qx.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qx.q, qx.s });

        // Reference: SK=1 (TNX_ROUTER_NAX_SPLITN=2, TNX_ROUTER_NAX_SPLITK=0)
        if (setenv("TNX_ROUTER_NAX_SPLITN", "2", 1) != 0) return error.SetEnvFailed;
        if (setenv("TNX_ROUTER_NAX_SPLITK", "0", 1) != 0) return error.SetEnvFailed;
        var r_ref = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
        defer r_ref.deinit();
        try evalSlice(&[_]mlx.mlx_array{ r_ref.inds_u32, r_ref.scores, r_ref.sg_logit });
        const ind_ref = (mlx.mlx_array_data_uint32(r_ref.inds_u32) orelse return error.NoHostData)[0..pairs_t];
        const sc_ref = (mlx.mlx_array_data_float32(r_ref.scores) orelse return error.NoHostData)[0..pairs_t];
        const sg_ref = (mlx.mlx_array_data_float32(r_ref.sg_logit) orelse return error.NoHostData)[0..m_test];

        for ([_][*:0]const u8{ "4", "8" }) |sk_str| {
            if (setenv("TNX_ROUTER_NAX_SPLITN", "2", 1) != 0) return error.SetEnvFailed;
            if (setenv("TNX_ROUTER_NAX_SPLITK", sk_str, 1) != 0) return error.SetEnvFailed;

            var runs: [4]RouterTopKGateOut = undefined;
            var ev_runs: [4 * 3]mlx.mlx_array = undefined;
            for (0..4) |ri| {
                runs[ri] = try moeRouterTopKGatePrefillI8(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, st);
                ev_runs[ri * 3 + 0] = runs[ri].inds_u32;
                ev_runs[ri * 3 + 1] = runs[ri].scores;
                ev_runs[ri * 3 + 2] = runs[ri].sg_logit;
            }
            defer for (0..4) |ri| runs[ri].deinit();
            try evalSlice(&ev_runs);

            const ind0 = (mlx.mlx_array_data_uint32(runs[0].inds_u32) orelse return error.NoHostData)[0..pairs_t];
            const sc0 = (mlx.mlx_array_data_float32(runs[0].scores) orelse return error.NoHostData)[0..pairs_t];
            const sg0 = (mlx.mlx_array_data_float32(runs[0].sg_logit) orelse return error.NoHostData)[0..m_test];

            var idx_mm: usize = 0;
            var rep_mm: usize = 0;
            var sc_max_abs: f64 = 0.0;
            var sg_max_abs: f64 = 0.0;
            for (0..pairs_t) |p_idx| {
                if (ind_ref[p_idx] != ind0[p_idx]) idx_mm += 1;
                sc_max_abs = @max(sc_max_abs, @abs(@as(f64, sc_ref[p_idx]) - @as(f64, sc0[p_idx])));
            }
            for (0..m_test) |m_idx| {
                sg_max_abs = @max(sg_max_abs, @abs(@as(f64, sg_ref[m_idx]) - @as(f64, sg0[m_idx])));
            }
            for (1..4) |ri| {
                const ind_r = (mlx.mlx_array_data_uint32(runs[ri].inds_u32) orelse return error.NoHostData)[0..pairs_t];
                const sc_r = (mlx.mlx_array_data_float32(runs[ri].scores) orelse return error.NoHostData)[0..pairs_t];
                const sg_r = (mlx.mlx_array_data_float32(runs[ri].sg_logit) orelse return error.NoHostData)[0..m_test];
                for (0..pairs_t) |p_idx| {
                    if (ind0[p_idx] != ind_r[p_idx]) rep_mm += 1;
                    if (@as(u32, @bitCast(sc0[p_idx])) != @as(u32, @bitCast(sc_r[p_idx]))) rep_mm += 1;
                }
                for (0..m_test) |m_idx| {
                    if (@as(u32, @bitCast(sg0[m_idx])) != @as(u32, @bitCast(sg_r[m_idx]))) rep_mm += 1;
                }
            }
            if (idx_mm != 0 or rep_mm != 0 or sc_max_abs >= 1e-4 or sg_max_abs >= 1e-4) {
                std.debug.print(
                    "Wave 10B Router Split-K SK={s} M={d}: idx_mm={d} rep4_mm={d} sc_max={e:.3} sg_max={e:.3} -> FAIL\n",
                    .{ std.mem.span(sk_str), m_test, idx_mm, rep_mm, sc_max_abs, sg_max_abs },
                );
                return error.ParityTestFailed;
            }
            std.debug.print(
                "  [Wave10B] Router Split-K SK={s} M={d}: idx_mm=0 rep4_mm=0 sc_max={e:.2} sg_max={e:.2} -> ok\n",
                .{ std.mem.span(sk_str), m_test, sc_max_abs, sg_max_abs },
            );
        }

        // Verify allow_splitn=false isolates B=1 from TNX_ROUTER_NAX_SPLITK
        if (m_test == 64) {
            if (setenv("TNX_ROUTER_NAX_SPLITN", "0", 1) != 0) return error.SetEnvFailed;
            if (setenv("TNX_ROUTER_NAX_SPLITK", "8", 1) != 0) return error.SetEnvFailed;
            var r_iso = try moeRouterTopKGatePrefillI8Scoped(qx.q, qx.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .float32, false, st);
            defer r_iso.deinit();
            try evalSlice(&[_]mlx.mlx_array{ r_iso.inds_u32, r_iso.scores, r_iso.sg_logit });
            const ind_iso = (mlx.mlx_array_data_uint32(r_iso.inds_u32) orelse return error.NoHostData)[0..pairs_t];
            var iso_mm: usize = 0;
            for (0..pairs_t) |p_idx| {
                if (ind_ref[p_idx] != ind_iso[p_idx]) iso_mm += 1;
            }
            if (iso_mm != 0) {
                std.debug.print("Wave 10B Router Split-K allow_splitn=false M=64: iso_mm={d} -> FAIL\n", .{iso_mm});
                return error.ParityTestFailed;
            }
        }
    }

    // 2. 40-layer pipelined async GPU benchmark at M in {64, 128, 256} (bf16 output, matching live serving path)
    const bench_iters: usize = 40;
    const arm_sn = [_][*:0]const u8{ "0", "2", "2", "2" };
    const arm_sk = [_][*:0]const u8{ "0", "0", "4", "8" };
    for ([_]usize{ 64, 128, 256 }) |m_bench| {
        const xb_buf = try alloc.alloc(f32, m_bench * k_dim);
        defer alloc.free(xb_buf);
        fillNormalBuf(xb_buf, 0x10B2_0000 +% @as(u64, @intCast(m_bench)), true);
        const xb_f32 = mlx.mlx_array_new_data(xb_buf.ptr, &[_]c_int{ @intCast(m_bench), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(xb_f32);
        var xb_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xb_bf);
        try mlx.check(mlx.mlx_astype(&xb_bf, xb_f32, .bfloat16, st));
        var qxb = try root.quantizeI8(xb_bf, fmt_k, .x, st);
        defer qxb.deinit();
        try evalSlice(&[_]mlx.mlx_array{ qxb.q, qxb.s });

        var ms_arms: [4]f64 = .{ 0.0, 0.0, 0.0, 0.0 };
        for (0..4) |arm_i| {
            if (setenv("TNX_ROUTER_NAX_SPLITN", arm_sn[arm_i], 1) != 0) return error.SetEnvFailed;
            if (setenv("TNX_ROUTER_NAX_SPLITK", arm_sk[arm_i], 1) != 0) return error.SetEnvFailed;
            for (0..4) |_| {
                var w0 = try moeRouterTopKGatePrefillI8(qxb.q, qxb.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
                defer w0.deinit();
                try evalSlice(&[_]mlx.mlx_array{ w0.inds_u32, w0.scores, w0.sg_logit });
            }
            try mlx.check(mlx.mlx_synchronize(st));
            const t_arm = nowNs();
            var outs_arm: [bench_iters]RouterTopKGateOut = undefined;
            var ev_arm: [bench_iters * 3]mlx.mlx_array = undefined;
            for (0..bench_iters) |bi| {
                outs_arm[bi] = try moeRouterTopKGatePrefillI8(qxb.q, qxb.s, qwr.q, qwr.s, wsg_rot, @intCast(topk), .bfloat16, st);
                ev_arm[bi * 3 + 0] = outs_arm[bi].inds_u32;
                ev_arm[bi * 3 + 1] = outs_arm[bi].scores;
                ev_arm[bi * 3 + 2] = outs_arm[bi].sg_logit;
            }
            try evalSlice(&ev_arm);
            try mlx.check(mlx.mlx_synchronize(st));
            ms_arms[arm_i] = @as(f64, @floatFromInt(nowNs() - t_arm)) / 1_000_000.0;
            for (0..bench_iters) |bi| outs_arm[bi].deinit();
        }
        std.debug.print(
            "  [Wave10B] Router 40L warm M={d} E=256 K=2048: MODE35={d:.3}ms | SK=1(BN=32)={d:.3}ms | SK=4={d:.3}ms (d={d:.3}ms) | SK=8={d:.3}ms (d={d:.3}ms)\n",
            .{
                m_bench,
                ms_arms[0],
                ms_arms[1],
                ms_arms[2],
                ms_arms[2] - ms_arms[1],
                ms_arms[3],
                ms_arms[3] - ms_arms[1],
            },
        );
    }

    std.debug.print("gpu-nax hint8_moe_fused: Wave 10B Router Split-K parity -> ok\n", .{});
}

test "gpu-nax: hint8_moe_fused Wave 10B Router Split-K parity" {
    try runWave10RouterSplitKParity(mlx.gpuStream());
}

/// Wave-13C parity, 0-ULP determinism, and 40-layer warm GPU microbench for fused Split-K Reduce + SwiGLU +
/// FWHT256 + B256F quantizer (`swigluQuantHint8FromSplitK`, `FUSED_MOE_MODE == 53`) vs exact sequential
/// Split-K `reduce(partials) -> swigluQuantHint8` across `SK in {2, 4}`, `INTER in {512, 1024}`, `M in {16, 32, 64, 128, 256}`.
pub fn runWave13FusedSkSwigluQuantParity(st: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const sv_4r = try SavedEnv.save("TNX_MOE_SWQ_4ROW");
    defer sv_4r.restore();
    const sv_fast = try SavedEnv.save("TNX_MOE_SWQ_FAST");
    defer sv_fast.restore();
    if (setenv("TNX_MOE_SWQ_4ROW", "0", 1) != 0) return error.SetEnvFailed;
    if (setenv("TNX_MOE_SWQ_FAST", "0", 1) != 0) return error.SetEnvFailed;

    const fmt_b256: bf64.Format = .{ .h = 256, .scale = .block, .b = 256 };

    // 1. Exact bit-for-bit parity (0-ULP on both int8 codes and f32 scales) + 4x repeat determinism
    for ([_]usize{ 512, 1024 }) |inter_u| {
        const nb_i = inter_u / 256;
        const w2_u = inter_u * 2;
        for ([_]c_int{ 2, 4 }) |sk_val| {
            const sk_u: usize = @intCast(sk_val);
            for ([_]usize{ 16, 32, 64, 128, 256 }) |m_u| {
                const part_buf = try alloc.alloc(f32, sk_u * m_u * w2_u);
                defer alloc.free(part_buf);
                fillNormalBuf(part_buf, 0x13C0_0000 +% @as(u64, @intCast(inter_u * 131 + sk_u * 31 + m_u)), true);

                const part_3d = mlx.mlx_array_new_data(part_buf.ptr, &[_]c_int{ sk_val, @intCast(m_u), @intCast(w2_u) }, 3, .float32);
                defer _ = mlx.mlx_array_free(part_3d);
                const part_2d = mlx.mlx_array_new_data(part_buf.ptr, &[_]c_int{ sk_val * @as(c_int, @intCast(m_u)), @intCast(w2_u) }, 2, .float32);
                defer _ = mlx.mlx_array_free(part_2d);

                // Exact sequential s=0..sk-1 FP32 reduction matching turbonax/src/kernels/reduce.metal
                var red_f32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(red_f32);
                try mlx.check(mlx.mlx_slice(&red_f32, part_2d, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(m_u), @intCast(w2_u) }, 2, &[_]c_int{ 1, 1 }, 2, st));
                for (1..sk_u) |si| {
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    const r0: c_int = @intCast(si * m_u);
                    const r1: c_int = @intCast((si + 1) * m_u);
                    try mlx.check(mlx.mlx_slice(&sl, part_2d, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r1, @intCast(w2_u) }, 2, &[_]c_int{ 1, 1 }, 2, st));
                    var nxt = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_add(&nxt, red_f32, sl, st));
                    _ = mlx.mlx_array_free(red_f32);
                    red_f32 = nxt;
                }

                var q_ref = try swigluQuantHint8(red_f32, fmt_b256, st);
                defer q_ref.deinit();

                // Fused 3D [sk, M, 2*INTER] (4x repeat for 0-ULP determinism) + 2D [sk*M, 2*INTER]
                var runs3d: [4]QuantI8 = undefined;
                var ev_arr: [12]mlx.mlx_array = undefined;
                for (0..4) |ri| {
                    runs3d[ri] = try swigluQuantHint8FromSplitK(part_3d, sk_val, fmt_b256, st);
                    ev_arr[ri * 2 + 0] = runs3d[ri].q;
                    ev_arr[ri * 2 + 1] = runs3d[ri].s;
                }
                defer for (0..4) |ri| runs3d[ri].deinit();

                var q_got2d = try swigluQuantHint8FromSplitK(part_2d, sk_val, fmt_b256, st);
                defer q_got2d.deinit();

                ev_arr[8] = q_ref.q;
                ev_arr[9] = q_ref.s;
                ev_arr[10] = q_got2d.q;
                ev_arr[11] = q_got2d.s;
                try evalSlice(&ev_arr);

                const q_len = m_u * inter_u;
                const s_len = nb_i * m_u;
                const ref_q = try readInt8AsI32(q_ref.q, q_len, st);
                defer alloc.free(ref_q);
                const got0_q = try readInt8AsI32(runs3d[0].q, q_len, st);
                defer alloc.free(got0_q);
                const got2d_q = try readInt8AsI32(q_got2d.q, q_len, st);
                defer alloc.free(got2d_q);

                const ref_s = (mlx.mlx_array_data_float32(q_ref.s) orelse return error.NoHostData)[0..s_len];
                const got0_s = (mlx.mlx_array_data_float32(runs3d[0].s) orelse return error.NoHostData)[0..s_len];
                const got2d_s = (mlx.mlx_array_data_float32(q_got2d.s) orelse return error.NoHostData)[0..s_len];

                var q_diffs: usize = 0;
                var s_bit_diffs: usize = 0;
                var d2_diffs: usize = 0;
                for (0..q_len) |i| {
                    if (got0_q[i] != ref_q[i]) q_diffs += 1;
                    if (got2d_q[i] != got0_q[i]) d2_diffs += 1;
                }
                for (0..s_len) |i| {
                    if (@as(u32, @bitCast(got0_s[i])) != @as(u32, @bitCast(ref_s[i]))) s_bit_diffs += 1;
                    if (@as(u32, @bitCast(got2d_s[i])) != @as(u32, @bitCast(got0_s[i]))) d2_diffs += 1;
                }

                var rep_diffs: usize = 0;
                for (1..4) |ri| {
                    const rq = try readInt8AsI32(runs3d[ri].q, q_len, st);
                    defer alloc.free(rq);
                    const rs = (mlx.mlx_array_data_float32(runs3d[ri].s) orelse return error.NoHostData)[0..s_len];
                    for (0..q_len) |i| {
                        if (rq[i] != got0_q[i]) rep_diffs += 1;
                    }
                    for (0..s_len) |i| {
                        if (@as(u32, @bitCast(rs[i])) != @as(u32, @bitCast(got0_s[i]))) rep_diffs += 1;
                    }
                }

                if (q_diffs != 0 or s_bit_diffs != 0 or d2_diffs != 0 or rep_diffs != 0) {
                    std.debug.print(
                        "Wave 13C Fused SK SwiGLU+Quant I={d} SK={d} M={d}: q_diffs={d} s_bit_diffs={d} d2_diffs={d} rep4_diffs={d} -> FAIL\n",
                        .{ inter_u, sk_val, m_u, q_diffs, s_bit_diffs, d2_diffs, rep_diffs },
                    );
                    return error.ParityTestFailed;
                }
            }
        }
    }

    // 2. 40-layer warm pipelined GPU benchmark at Qwen4 shared_gate_up shapes: (M=64, SK=4) and (M=128, SK=2), INTER=512
    const bench_iters: usize = 40;
    const BenchCase = struct { m: usize, sk: c_int };
    for ([_]BenchCase{ .{ .m = 64, .sk = 4 }, .{ .m = 128, .sk = 2 }, .{ .m = 256, .sk = 2 } }) |bc| {
        const inter_b: usize = 512;
        const w2_b: usize = 1024;
        const sk_u: usize = @intCast(bc.sk);
        const pb = try alloc.alloc(f32, sk_u * bc.m * w2_b);
        defer alloc.free(pb);
        fillNormalBuf(pb, 0x13C9_0000 +% @as(u64, @intCast(bc.m)), true);
        const p3 = mlx.mlx_array_new_data(pb.ptr, &[_]c_int{ bc.sk, @intCast(bc.m), @intCast(w2_b) }, 3, .float32);
        defer _ = mlx.mlx_array_free(p3);

        // Warmup both arms
        for (0..4) |_| {
            var sum_w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum_w);
            try mlx.check(mlx.mlx_sum_axis(&sum_w, p3, 0, false, st));
            var qw0 = try swigluQuantHint8(sum_w, fmt_b256, st);
            defer qw0.deinit();
            var qw1 = try swigluQuantHint8FromSplitK(p3, bc.sk, fmt_b256, st);
            defer qw1.deinit();
            try evalSlice(&[_]mlx.mlx_array{ qw0.q, qw0.s, qw1.q, qw1.s });
        }

        // Unfused: reduce(partials) -> swigluQuantHint8
        try mlx.check(mlx.mlx_synchronize(st));
        const t_unf = nowNs();
        var unf_outs: [bench_iters]QuantI8 = undefined;
        var unf_ev: [bench_iters * 2]mlx.mlx_array = undefined;
        for (0..bench_iters) |bi| {
            var red = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(red);
            try mlx.check(mlx.mlx_sum_axis(&red, p3, 0, false, st));
            unf_outs[bi] = try swigluQuantHint8(red, fmt_b256, st);
            unf_ev[bi * 2 + 0] = unf_outs[bi].q;
            unf_ev[bi * 2 + 1] = unf_outs[bi].s;
        }
        try evalSlice(&unf_ev);
        try mlx.check(mlx.mlx_synchronize(st));
        const ms_unf = @as(f64, @floatFromInt(nowNs() - t_unf)) / 1_000_000.0;
        for (0..bench_iters) |bi| unf_outs[bi].deinit();

        // Fused: swigluQuantHint8FromSplitK (1 dispatch)
        try mlx.check(mlx.mlx_synchronize(st));
        const t_fus = nowNs();
        var fus_outs: [bench_iters]QuantI8 = undefined;
        var fus_ev: [bench_iters * 2]mlx.mlx_array = undefined;
        for (0..bench_iters) |bi| {
            fus_outs[bi] = try swigluQuantHint8FromSplitK(p3, bc.sk, fmt_b256, st);
            fus_ev[bi * 2 + 0] = fus_outs[bi].q;
            fus_ev[bi * 2 + 1] = fus_outs[bi].s;
        }
        try evalSlice(&fus_ev);
        try mlx.check(mlx.mlx_synchronize(st));
        const ms_fus = @as(f64, @floatFromInt(nowNs() - t_fus)) / 1_000_000.0;
        for (0..bench_iters) |bi| fus_outs[bi].deinit();

        std.debug.print(
            "  [Wave13C] Fused SK SwiGLU+Quant 40L warm M={d:3} SK={d} I={d}: unfused={d:.3}ms fused={d:.3}ms ({d:.2}x, delta={d:.3}ms)\n",
            .{ bc.m, bc.sk, inter_b, ms_unf, ms_fus, ms_unf / @max(ms_fus, 1e-6), ms_fus - ms_unf },
        );
    }

    std.debug.print("gpu-nax hint8_moe_fused: Wave 13C Fused Split-K SwiGLU+Quant parity (0-ULP) -> ok\n", .{});
}

test "gpu-nax: hint8_moe_fused Wave 13C Fused Split-K SwiGLU+Quant parity" {
    try runWave13FusedSkSwigluQuantParity(mlx.gpuStream());
}

/// Wave 28B-1 parity check: `TNX_SUM_TOPK_V4=1` (`SUM_TOPK_VEC8`, 16B `uint4` + `simd_broadcast` `rows[8]`)
/// vs `TNX_SUM_TOPK_V4=0` across `MODE 43` (`moeSumTopKWithShared[Inv]`) and `MODE 13` (`moeSumTopK[Inv]`),
/// testing `bf16` and `f16` inputs, `bf16`/`f16`/`f32` outputs, `TOPK = 8` and `TOPK = 4`, and non-2048 `K = 264`.
pub fn runWave28SumTopKV4Parity(st: mlx.mlx_stream) !void {
    if (mlx.noGpuBackend() or !sdk.mlx_device.naxAvailable()) return;
    const alloc = std.heap.c_allocator;
    defer {
        _ = setenv("TNX_SUM_TOPK_V4", "0", 1);
        resetSumTopKV4EnvForTest();
    }

    const cases = [_]struct { m: usize, k: usize, topk: usize }{
        .{ .m = 64, .k = 2048, .topk = 8 },
        .{ .m = 17, .k = 264, .topk = 4 },
    };
    for (cases) |cs| {
        const total_pairs = cs.m * cs.topk;
        const y_buf = try alloc.alloc(f32, total_pairs * cs.k);
        defer alloc.free(y_buf);
        const sh_buf = try alloc.alloc(f32, cs.m * cs.k);
        defer alloc.free(sh_buf);
        const gt_buf = try alloc.alloc(f32, cs.m);
        defer alloc.free(gt_buf);
        const inv_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inv_buf);

        fillNormalBuf(y_buf, 0x28B1_0001 + @as(u64, cs.k), true);
        fillNormalBuf(sh_buf, 0x28B1_0002 + @as(u64, cs.k), true);
        fillNormalBuf(gt_buf, 0x28B1_0003 + @as(u64, cs.k), true);
        // Deterministic bijective permutation of 0..total_pairs-1.
        for (0..total_pairs) |i| inv_buf[i] = @intCast((i * 37 + 13) % total_pairs);

        const y_f32 = mlx.mlx_array_new_data(y_buf.ptr, &[_]c_int{ @intCast(total_pairs), @intCast(cs.k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(y_f32);
        const sh_f32 = mlx.mlx_array_new_data(sh_buf.ptr, &[_]c_int{ @intCast(cs.m), @intCast(cs.k) }, 2, .float32);
        defer _ = mlx.mlx_array_free(sh_f32);
        const gt_f32 = mlx.mlx_array_new_data(gt_buf.ptr, &[_]c_int{@intCast(cs.m)}, 1, .float32);
        defer _ = mlx.mlx_array_free(gt_f32);
        const inv_arr = mlx.mlx_array_new_data(inv_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inv_arr);
        const dep_val = [_]i32{1};
        const dep_arr = mlx.mlx_array_new_data(&dep_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(dep_arr);

        for ([_]mlx.mlx_dtype{ .bfloat16, .float16 }) |in_dt| {
            var y_in = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_in);
            try mlx.check(mlx.mlx_astype(&y_in, y_f32, in_dt, st));
            var sh_in = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sh_in);
            try mlx.check(mlx.mlx_astype(&sh_in, sh_f32, in_dt, st));
            var gt_in = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gt_in);
            try mlx.check(mlx.mlx_astype(&gt_in, gt_f32, in_dt, st));
            try evalSlice(&[_]mlx.mlx_array{ y_in, sh_in, sh_f32, gt_in, inv_arr, dep_arr });

            for ([_]mlx.mlx_dtype{ in_dt, .float32 }) |out_dt| {
                if (setenv("TNX_SUM_TOPK_V4", "0", 1) != 0) return error.SetEnvFailed;
                resetSumTopKV4EnvForTest();
                const ref_sh_inv = try moeSumTopKWithSharedInv(y_in, inv_arr, sh_in, gt_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_sh_inv);
                const ref_sh_inv_dep = try moeSumTopKWithSharedInvWithDep(y_in, inv_arr, dep_arr, sh_f32, gt_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_sh_inv_dep);
                const ref_sh_pl = try moeSumTopKWithShared(y_in, sh_in, gt_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_sh_pl);
                const ref_pl_inv = try moeSumTopKInv(y_in, inv_arr, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_pl_inv);
                const ref_pl_inv_dep = try moeSumTopKInvWithDep(y_in, inv_arr, dep_arr, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_pl_inv_dep);
                const ref_pl = try moeSumTopK(y_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(ref_pl);

                if (setenv("TNX_SUM_TOPK_V4", "1", 1) != 0) return error.SetEnvFailed;
                resetSumTopKV4EnvForTest();
                const got_sh_inv = try moeSumTopKWithSharedInv(y_in, inv_arr, sh_in, gt_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_sh_inv);
                const got_sh_inv_dep = try moeSumTopKWithSharedInvWithDep(y_in, inv_arr, dep_arr, sh_f32, gt_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_sh_inv_dep);
                const got_sh_pl = try moeSumTopKWithShared(y_in, sh_in, gt_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_sh_pl);
                const got_pl_inv = try moeSumTopKInv(y_in, inv_arr, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_pl_inv);
                const got_pl_inv_dep = try moeSumTopKInvWithDep(y_in, inv_arr, dep_arr, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_pl_inv_dep);
                const got_pl = try moeSumTopK(y_in, @intCast(cs.m), @intCast(cs.k), @intCast(cs.topk), out_dt, st);
                defer _ = mlx.mlx_array_free(got_pl);

                const pairs = [_][2]mlx.mlx_array{
                    .{ ref_sh_inv, got_sh_inv },
                    .{ ref_sh_inv_dep, got_sh_inv_dep },
                    .{ ref_sh_pl, got_sh_pl },
                    .{ ref_pl_inv, got_pl_inv },
                    .{ ref_pl_inv_dep, got_pl_inv_dep },
                    .{ ref_pl, got_pl },
                };
                const n_el = cs.m * cs.k;
                for (pairs) |pr| {
                    var r32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(r32);
                    var g32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(g32);
                    try mlx.check(mlx.mlx_astype(&r32, pr[0], .float32, st));
                    try mlx.check(mlx.mlx_astype(&g32, pr[1], .float32, st));
                    try evalSlice(&[_]mlx.mlx_array{ r32, g32 });
                    const rp = (mlx.mlx_array_data_float32(r32) orelse return error.NoHostData)[0..n_el];
                    const gp = (mlx.mlx_array_data_float32(g32) orelse return error.NoHostData)[0..n_el];
                    for (rp, gp) |rv, gv| {
                        if (@as(u32, @bitCast(rv)) != @as(u32, @bitCast(gv))) return error.ParityTestFailed;
                    }
                }
            }
        }
    }
    std.debug.print("gpu-nax hint8_moe_fused: Wave 28B-1 TNX_SUM_TOPK_V4=1 MODE 13 + MODE 43 (bf16+f16, K=2048/264, TOPK=8/4) 0-ULP -> ok\n", .{});
}

test "gpu-nax: hint8_moe_fused Wave 28B-1 TNX_SUM_TOPK_V4 parity" {
    try runWave28SumTopKV4Parity(mlx.gpuStream());
}
