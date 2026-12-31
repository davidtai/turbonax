// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Quicksilver CBC runtime dispatch for pooled multi-request GDN lazy-commit verify (PR 2):
//!   - `encodeLazyVerifyPoolRot{,Fc}` + `prewarmLazyVerifyPoolRotFc`   (`TL <= 4` or `TL <= 8`, BF16 `x_rot`)
//!   - `encodeLazyVerifyPoolQuant{,Fc}` + `prewarmLazyVerifyPoolQuantFc` (`TL <= 4` or `TL <= 8`, NaN-safe INT8 `xq`/`xs`)
//!
//! Launches `GdnDecode1DispCore::run_lazy_verify` (`Grid = (1, 16, B)`, `TG = (32, 8, 1)`):
//! replays `prev_acc[place]` steps of `(prev_pk, prev_pv, prev_pg, prev_conv_in)` along `prev_path[place]`
//! into `state_out[place]` (in-place safe; skips write when `state_out == state_in` and `prev_acc <= 0`),
//! then runs `req.rows` (`1..TL`) linear verify steps with fused 128-leaf binary-tree `x_in @ w_ab`,
//! writes `(cur_pk, cur_pv, cur_pg, cur_conv_in)` for the next round, and emits FWHT-256 `x_rot` or `(xq, xs)`.
//! Linear verify rows only (`verify_shape == .linear`); tree verify (`verify_shape == .tree`) is refused fail-closed.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = qs.op_contract;
const fusion = @import("quickgroup_fusion");
const gen = @import("turbonax_fusion_generated");
const fc_pipeline = @import("fc_pipeline");
const req_table = @import("request_table");
const common = @import("common.zig");
const graphs = @import("graphs.zig");
const lazy_graphs = @import("lazy_verify_graphs.zig");

pub const SUPPORTED_HK: u32 = lazy_graphs.SUPPORTED_HK; // 16
pub const SUPPORTED_HV: u32 = lazy_graphs.SUPPORTED_HV; // 32
pub const SUPPORTED_DK: u32 = lazy_graphs.SUPPORTED_DK; // 128
pub const SUPPORTED_DV: u32 = lazy_graphs.SUPPORTED_DV; // 128
pub const SUPPORTED_CONV_DIM: u32 = lazy_graphs.SUPPORTED_CONV_DIM; // 8192
pub const SUPPORTED_K_DIM: u32 = lazy_graphs.SUPPORTED_K_DIM; // 2048
pub const SUPPORTED_ROW_DIM: u32 = SUPPORTED_HV * SUPPORTED_DV; // 4096
pub const SUPPORTED_FWHT_BLOCKS: u32 = SUPPORTED_ROW_DIM / 256; // 16
pub const SUPPORTED_MAX_PREV_TL: u32 = 16;
pub const SUPPORTED_MAX_VERIFY_TL: u32 = 8;
pub const LAZY_VERIFY_TG_THREADS: u32 = 256; // (32, 8, 1)
pub const SIMD_WIDTH: u32 = 32;
pub const DEFAULT_EPS: f32 = 1e-6;
pub const DEFAULT_QUANT_SCALE_FLOOR: f32 = graphs.unified.DEFAULT_QUANT_SCALE_FLOOR;

const DT_BF16: op_contract.DTypeSet = op_contract.DTypeSet.only(.bfloat16);
const DT_F32: op_contract.DTypeSet = op_contract.DTypeSet.only(.float32);
const DT_I8: op_contract.DTypeSet = op_contract.DTypeSet.only(.int8);
const DT_I32: op_contract.DTypeSet = op_contract.DTypeSet.only(.int32);
const DT_U32: op_contract.DTypeSet = op_contract.DTypeSet.only(.uint32);

fn roArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn woArg(comptime rank: op_contract.Rank, comptime dtypes: op_contract.DTypeSet) op_contract.ArgContract(common.Route) {
    return .{
        .role = .buffer_wo,
        .required = true,
        .rank = rank,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    };
}

/// Current-round draft verification topology: linear verify rows only; tree verify is refused.
pub const LazyVerifyShape = enum(u8) {
    linear,
    tree,
};

pub const LazyVerifyTlBucket = enum(u8) {
    tl4 = 4,
    tl8 = 8,

    pub fn maxTl(self: LazyVerifyTlBucket) u32 {
        return @backingInt(self);
    }
};

pub fn selectLazyVerifyTlBucket(max_req_rows: u32) common.DispatchError!LazyVerifyTlBucket {
    if (max_req_rows == 0 or max_req_rows > SUPPORTED_MAX_VERIFY_TL) return error.InvalidShape;
    return if (max_req_rows <= 4) .tl4 else .tl8;
}

pub fn lazyVerifyPoolRotBundle(bucket: LazyVerifyTlBucket) qs.KernelBundle {
    return switch (bucket) {
        .tl4 => .{
            .fn_name_z = gen.gdn_lazy_verify_pool_tl4_fwht256_rot_bf16_metal_fn,
            .msl_source = gen.gdn_lazy_verify_pool_tl4_fwht256_rot_bf16_metal_msl,
            .math_mode = gen.gdn_lazy_verify_pool_tl4_fwht256_rot_bf16_metal_math_mode,
        },
        .tl8 => .{
            .fn_name_z = gen.gdn_lazy_verify_pool_tl8_fwht256_rot_bf16_metal_fn,
            .msl_source = gen.gdn_lazy_verify_pool_tl8_fwht256_rot_bf16_metal_msl,
            .math_mode = gen.gdn_lazy_verify_pool_tl8_fwht256_rot_bf16_metal_math_mode,
        },
    };
}

pub fn lazyVerifyPoolQuantBundle(bucket: LazyVerifyTlBucket) qs.KernelBundle {
    return switch (bucket) {
        .tl4 => .{
            .fn_name_z = gen.gdn_lazy_verify_pool_tl4_fwht256_quant_bf16_metal_fn,
            .msl_source = gen.gdn_lazy_verify_pool_tl4_fwht256_quant_bf16_metal_msl,
            .math_mode = gen.gdn_lazy_verify_pool_tl4_fwht256_quant_bf16_metal_math_mode,
        },
        .tl8 => .{
            .fn_name_z = gen.gdn_lazy_verify_pool_tl8_fwht256_quant_bf16_metal_fn,
            .msl_source = gen.gdn_lazy_verify_pool_tl8_fwht256_quant_bf16_metal_msl,
            .math_mode = gen.gdn_lazy_verify_pool_tl8_fwht256_quant_bf16_metal_math_mode,
        },
    };
}

pub fn allServedLazyVerifyBundles() []const qs.KernelBundle {
    const S = struct {
        const bundles = [_]qs.KernelBundle{
            lazyVerifyPoolRotBundle(.tl4),
            lazyVerifyPoolRotBundle(.tl8),
            lazyVerifyPoolQuantBundle(.tl4),
            lazyVerifyPoolQuantBundle(.tl8),
        };
    };
    return &S.bundles;
}

fn isServedQsStride(qs_stride: u32) bool {
    return qs_stride == SUPPORTED_CONV_DIM or qs_stride == graphs.SUPPORTED_QKV_STRIDE;
}

fn isSameStateTensor(state_in: qs.Tensor, state_out: qs.Tensor) u32 {
    const pb = state_in.mtlBuf() orelse return 0;
    const ob = state_out.mtlBuf() orelse return 0;
    return if (pb == ob and state_in.byteOffset() == state_out.byteOffset() and state_in.nbytes() == state_out.nbytes()) 1 else 0;
}

// ============================================================================
// 1. Pooled Lazy-Commit Verify — BF16 Rotated Output (`x_rot`)
// ============================================================================

pub const LazyVerifyPoolRotArg = enum(u8) {
    qkv,
    x_in,
    w_ab,
    state_in,
    prev_pk,
    prev_pv,
    prev_pg,
    prev_conv_in,
    prev_acc,
    prev_path,
    conv_w,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    z_buf,
    norm_w,
    req_table,
    state_out,
    cur_pk,
    cur_pv,
    cur_pg,
    cur_conv_in,
    x_rot,
};

pub const LazyVerifyPoolRotDims = struct {
    places: u32,
    batch: u32,
    m_tot: u32,
    prev_tl_cap: u32,
    tl_bucket: LazyVerifyTlBucket,
    k_dim: u32,
    qs_stride: u32,
    z_off: u32,
    z_stride: u32,
    eps_bits: u32,
    flags: u32,
};

pub const LazyVerifyPoolRotConfig = struct {
    requests: []const req_table.Request,
    verify_shape: LazyVerifyShape,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    eps: f32 = DEFAULT_EPS,
    flags: u32 = 0,
};

pub const LazyVerifyPoolRotSpec = struct {
    qkv: qs.Tensor,
    x_in: qs.Tensor,
    w_ab: qs.Tensor,
    state_in: qs.Tensor,
    prev_pk: qs.Tensor,
    prev_pv: qs.Tensor,
    prev_pg: qs.Tensor,
    prev_conv_in: qs.Tensor,
    prev_acc: qs.Tensor,
    prev_path: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    req_table: qs.Tensor,
    state_out: qs.Tensor,
    cur_pk: qs.Tensor,
    cur_pv: qs.Tensor,
    cur_pg: qs.Tensor,
    cur_conv_in: qs.Tensor,
    x_rot: qs.Tensor,
    requests: []const req_table.Request,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    eps: f32 = DEFAULT_EPS,
    /// When true, previous-round accepted paths are linear (`0, 1, ..., prev_L-1`, e.g. DFlash2 /
    /// MTP linear drafts): skips dependent device `prev_path[]` reads during lazy commit.
    /// Caller promise the kernel cannot check: passing a branching tree with `linear_prev_path = true`
    /// silently commits the wrong rows. Set only from the single round planner that knows chain
    /// vs tree (DFlash2 tree rounds are NOT linear), never as a default at a call site.
    linear_prev_path: bool = false,
    /// Required: linear verify rows only; passing `.tree` is refused fail-closed (`error.InvalidShape`).
    verify_shape: LazyVerifyShape,
};

pub const LazyVerifyPoolRotFcKey = struct {
    bucket: LazyVerifyTlBucket = .tl4,
    k_dim: u32 = SUPPORTED_K_DIM,
    qs_stride: u32 = graphs.SUPPORTED_QKV_STRIDE,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    z_stride: u32 = graphs.SUPPORTED_Z_STRIDE,
    eps_bits: u32 = @bitCast(DEFAULT_EPS),
};

fn validateCommonLazyVerify(
    comptime Arg: type,
    facts: *const op_contract.Facts(Arg),
    requests: []const req_table.Request,
    z_off: u32,
    eps: f32,
    flags: u32,
    verify_shape: LazyVerifyShape,
) op_contract.Error!LazyVerifyPoolRotDims {
    if (verify_shape != .linear) return error.InvalidShape;
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const allowed_flags: u32 = lazy_graphs.LAZY_VERIFY_FLAG_INPLACE | lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH;
    if ((flags & ~allowed_flags) != 0) return error.InvalidShape;

    const qkv_f = facts.get(.qkv) orelse return error.InvalidShape;
    const m_tot = try op_contract.checkedPosDimU32(qkv_f.shape[0]);
    const qs_stride = try op_contract.checkedPosDimU32(qkv_f.shape[1]);
    if (!isServedQsStride(qs_stride)) return error.InvalidShape;

    const x_f = facts.get(.x_in) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(x_f.shape[0]) != m_tot) return error.InvalidShape;
    const k_dim = try op_contract.checkedPosDimU32(x_f.shape[1]);
    if (k_dim != SUPPORTED_K_DIM) return error.InvalidShape;

    const wab_f = facts.get(.w_ab) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(wab_f.shape[0]) != k_dim or
        try op_contract.checkedPosDimU32(wab_f.shape[1]) != 2 * SUPPORTED_HV)
    {
        return error.InvalidShape;
    }

    const st_in = facts.get(.state_in) orelse return error.InvalidShape;
    const places = try op_contract.checkedPosDimU32(st_in.shape[0]);
    if (places > req_table.MAX_REQUESTS) return error.InvalidShape;
    if (st_in.shape[1] != @as(i32, @intCast(SUPPORTED_HV)) or
        st_in.shape[2] != @as(i32, @intCast(SUPPORTED_DV)) or
        st_in.shape[3] != @as(i32, @intCast(SUPPORTED_DK)))
    {
        return error.InvalidShape;
    }

    const st_out = facts.get(.state_out) orelse return error.InvalidShape;
    if (st_out.shape[0] != st_in.shape[0] or
        st_out.shape[1] != st_in.shape[1] or
        st_out.shape[2] != st_in.shape[2] or
        st_out.shape[3] != st_in.shape[3])
    {
        return error.InvalidShape;
    }

    const cur_pk = facts.get(.cur_pk) orelse return error.InvalidShape;
    if (cur_pk.shape[0] != @as(i32, @intCast(places)) or
        cur_pk.shape[2] != @as(i32, @intCast(SUPPORTED_HK)) or
        cur_pk.shape[3] != @as(i32, @intCast(SUPPORTED_DK)))
    {
        return error.InvalidShape;
    }
    const cur_tl_cap = try op_contract.checkedPosDimU32(cur_pk.shape[1]);
    const tl_bucket: LazyVerifyTlBucket = switch (cur_tl_cap) {
        4 => .tl4,
        8 => .tl8,
        else => return error.InvalidShape,
    };

    const cur_pv = facts.get(.cur_pv) orelse return error.InvalidShape;
    if (cur_pv.shape[0] != @as(i32, @intCast(places)) or
        cur_pv.shape[1] != @as(i32, @intCast(cur_tl_cap)) or
        cur_pv.shape[2] != @as(i32, @intCast(SUPPORTED_HV)) or
        cur_pv.shape[3] != @as(i32, @intCast(SUPPORTED_DV)))
    {
        return error.InvalidShape;
    }

    const cur_pg = facts.get(.cur_pg) orelse return error.InvalidShape;
    if (cur_pg.shape[0] != @as(i32, @intCast(places)) or
        cur_pg.shape[1] != @as(i32, @intCast(cur_tl_cap)) or
        cur_pg.shape[2] != @as(i32, @intCast(SUPPORTED_HV)) or
        cur_pg.shape[3] != 2)
    {
        return error.InvalidShape;
    }

    const cur_ci = facts.get(.cur_conv_in) orelse return error.InvalidShape;
    if (cur_ci.shape[0] != @as(i32, @intCast(places)) or
        cur_ci.shape[1] != @as(i32, @intCast(3 + cur_tl_cap)) or
        cur_ci.shape[2] != @as(i32, @intCast(SUPPORTED_CONV_DIM)))
    {
        return error.InvalidShape;
    }

    const prev_pk = facts.get(.prev_pk) orelse return error.InvalidShape;
    if (prev_pk.shape[0] != @as(i32, @intCast(places)) or
        prev_pk.shape[2] != @as(i32, @intCast(SUPPORTED_HK)) or
        prev_pk.shape[3] != @as(i32, @intCast(SUPPORTED_DK)))
    {
        return error.InvalidShape;
    }
    const prev_tl_cap = try op_contract.checkedPosDimU32(prev_pk.shape[1]);
    if (prev_tl_cap > SUPPORTED_MAX_PREV_TL) return error.InvalidShape;

    const prev_pv = facts.get(.prev_pv) orelse return error.InvalidShape;
    if (prev_pv.shape[0] != @as(i32, @intCast(places)) or
        prev_pv.shape[1] != @as(i32, @intCast(prev_tl_cap)) or
        prev_pv.shape[2] != @as(i32, @intCast(SUPPORTED_HV)) or
        prev_pv.shape[3] != @as(i32, @intCast(SUPPORTED_DV)))
    {
        return error.InvalidShape;
    }

    const prev_pg = facts.get(.prev_pg) orelse return error.InvalidShape;
    if (prev_pg.shape[0] != @as(i32, @intCast(places)) or
        prev_pg.shape[1] != @as(i32, @intCast(prev_tl_cap)) or
        prev_pg.shape[2] != @as(i32, @intCast(SUPPORTED_HV)) or
        prev_pg.shape[3] != 2)
    {
        return error.InvalidShape;
    }

    const prev_ci = facts.get(.prev_conv_in) orelse return error.InvalidShape;
    if (prev_ci.shape[0] != @as(i32, @intCast(places)) or
        prev_ci.shape[1] != @as(i32, @intCast(3 + prev_tl_cap)) or
        prev_ci.shape[2] != @as(i32, @intCast(SUPPORTED_CONV_DIM)))
    {
        return error.InvalidShape;
    }

    const prev_acc = facts.get(.prev_acc) orelse return error.InvalidShape;
    if (prev_acc.shape[0] != @as(i32, @intCast(places))) return error.InvalidShape;

    const prev_path = facts.get(.prev_path) orelse return error.InvalidShape;
    if (prev_path.shape[0] != @as(i32, @intCast(places)) or
        prev_path.shape[1] != @as(i32, @intCast(prev_tl_cap)))
    {
        return error.InvalidShape;
    }

    const cw = facts.get(.conv_w) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(cw.shape[0]) != SUPPORTED_CONV_DIM or
        try op_contract.checkedPosDimU32(cw.shape[1]) != 4)
    {
        return error.InvalidShape;
    }
    if ((facts.get(.a_log) orelse return error.InvalidShape).shape[0] != @as(i32, @intCast(SUPPORTED_HV))) return error.InvalidShape;
    if ((facts.get(.dt_bias) orelse return error.InvalidShape).shape[0] != @as(i32, @intCast(SUPPORTED_HV))) return error.InvalidShape;
    if ((facts.get(.q_scale) orelse return error.InvalidShape).shape[0] != 1) return error.InvalidShape;
    if ((facts.get(.k_scale) orelse return error.InvalidShape).shape[0] != 1) return error.InvalidShape;
    if ((facts.get(.norm_w) orelse return error.InvalidShape).shape[0] != @as(i32, @intCast(SUPPORTED_DV))) return error.InvalidShape;

    const z_f = facts.get(.z_buf) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(z_f.shape[0]) != m_tot) return error.InvalidShape;
    const z_stride = try op_contract.checkedPosDimU32(z_f.shape[1]);
    if ((z_off & 3) != 0 or (z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, z_stride) < @as(u64, z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;

    req_table.check(requests, .{
        .m_tot = m_tot,
        .places = places,
        .cap = std.math.maxInt(u32),
    }) catch return error.InvalidShape;
    for (requests) |r| {
        if (r.rows > cur_tl_cap) return error.InvalidShape;
    }

    const batch: u32 = @intCast(requests.len);
    const rt = facts.get(.req_table) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(rt.shape[0]) != batch or
        try op_contract.checkedPosDimU32(rt.shape[1]) != req_table.WORDS)
    {
        return error.InvalidShape;
    }

    return .{
        .places = places,
        .batch = batch,
        .m_tot = m_tot,
        .prev_tl_cap = prev_tl_cap,
        .tl_bucket = tl_bucket,
        .k_dim = k_dim,
        .qs_stride = qs_stride,
        .z_off = z_off,
        .z_stride = z_stride,
        .eps_bits = @bitCast(eps),
        .flags = flags,
    };
}

fn validateLazyVerifyRotDims(
    facts: *const op_contract.Facts(LazyVerifyPoolRotArg),
    cfg: LazyVerifyPoolRotConfig,
) op_contract.Error!op_contract.Need(LazyVerifyPoolRotArg, LazyVerifyPoolRotDims) {
    const dims = try validateCommonLazyVerify(
        LazyVerifyPoolRotArg,
        facts,
        cfg.requests,
        cfg.z_off,
        cfg.eps,
        cfg.flags,
        cfg.verify_shape,
    );
    const xr = facts.get(.x_rot) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xr.shape[0]) != dims.m_tot or
        try op_contract.checkedPosDimU32(xr.shape[1]) != SUPPORTED_ROW_DIM)
    {
        return error.InvalidShape;
    }

    const p64: u64 = dims.places;
    const m64: u64 = dims.m_tot;
    const prev_tl: u64 = dims.prev_tl_cap;
    const cur_tl: u64 = dims.tl_bucket.maxTl();
    const state_elems: u64 = p64 * SUPPORTED_HV * SUPPORTED_DV * SUPPORTED_DK;
    return .{
        .dims = dims,
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(m64, dims.qs_stride),
            .x_in = try op_contract.checkedMulU64(m64, dims.k_dim),
            .w_ab = @as(u64, dims.k_dim) * 2 * SUPPORTED_HV,
            .state_in = state_elems,
            .prev_pk = p64 * prev_tl * SUPPORTED_HK * SUPPORTED_DK,
            .prev_pv = p64 * prev_tl * SUPPORTED_HV * SUPPORTED_DV,
            .prev_pg = p64 * prev_tl * SUPPORTED_HV * 2,
            .prev_conv_in = p64 * (3 + prev_tl) * SUPPORTED_CONV_DIM,
            .prev_acc = p64,
            .prev_path = p64 * prev_tl,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * 4,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = try op_contract.checkedMulU64(m64, dims.z_stride),
            .norm_w = SUPPORTED_DV,
            .req_table = @as(u64, dims.batch) * req_table.WORDS,
            .state_out = state_elems,
            .cur_pk = p64 * cur_tl * SUPPORTED_HK * SUPPORTED_DK,
            .cur_pv = p64 * cur_tl * SUPPORTED_HV * SUPPORTED_DV,
            .cur_pg = p64 * cur_tl * SUPPORTED_HV * 2,
            .cur_conv_in = p64 * (3 + cur_tl) * SUPPORTED_CONV_DIM,
            .x_rot = m64 * SUPPORTED_ROW_DIM,
        }),
    };
}

pub const LAZY_VERIFY_POOL_ROT_CONTRACT: op_contract.OpContract(
    LazyVerifyPoolRotArg,
    common.Route,
    LazyVerifyPoolRotConfig,
    LazyVerifyPoolRotDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.exact(2), DT_BF16),
        .x_in = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .prev_pk = roArg(op_contract.Rank.exact(4), DT_BF16),
        .prev_pv = roArg(op_contract.Rank.exact(4), DT_BF16),
        .prev_pg = roArg(op_contract.Rank.exact(4), DT_F32),
        .prev_conv_in = roArg(op_contract.Rank.exact(3), DT_BF16),
        .prev_acc = roArg(op_contract.Rank.exact(1), DT_I32),
        .prev_path = roArg(op_contract.Rank.exact(2), DT_I32),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.exact(1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.exact(1), DT_BF16),
        .z_buf = roArg(op_contract.Rank.exact(2), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .req_table = roArg(op_contract.Rank.exact(2), DT_U32),
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(LazyVerifyPoolRotArg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(LazyVerifyPoolRotArg.state_in),
        },
        .cur_pk = woArg(op_contract.Rank.exact(4), DT_BF16),
        .cur_pv = woArg(op_contract.Rank.exact(4), DT_BF16),
        .cur_pg = woArg(op_contract.Rank.exact(4), DT_F32),
        .cur_conv_in = woArg(op_contract.Rank.exact(3), DT_BF16),
        .x_rot = woArg(op_contract.Rank.exact(2), DT_BF16),
    }),
    .kernels = .init(.{
        .metal = &.{
            gen.gdn_lazy_verify_pool_tl4_fwht256_rot_bf16_metal_fn,
            gen.gdn_lazy_verify_pool_tl8_fwht256_rot_bf16_metal_fn,
        },
    }),
    .dims = validateLazyVerifyRotDims,
};

pub fn buildLazyVerifyPoolRotFnConstants(key: LazyVerifyPoolRotFcKey) qs.Error!qs.FnConstants {
    var fc = qs.FnConstants.none;
    switch (key.bucket) {
        .tl4 => {
            const root = lazy_graphs.graph_gdn_lazy_verify_pool_tl4_fwht256_rot_bf16.single;
            try fusion.params.putFnConst(root, "k_dim", &fc, key.k_dim);
            try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
            try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
            try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
            try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
        },
        .tl8 => {
            const root = lazy_graphs.graph_gdn_lazy_verify_pool_tl8_fwht256_rot_bf16.single;
            try fusion.params.putFnConst(root, "k_dim", &fc, key.k_dim);
            try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
            try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
            try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
            try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
        },
    }
    return fc;
}

pub fn prewarmLazyVerifyPoolRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: LazyVerifyPoolRotFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const fc = try buildLazyVerifyPoolRotFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, lazyVerifyPoolRotBundle(key.bucket), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < LAZY_VERIFY_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn lazyVerifyRotFacts(spec: LazyVerifyPoolRotSpec) op_contract.Facts(LazyVerifyPoolRotArg) {
    return .init(.{
        .qkv = spec.qkv.facts(),
        .x_in = spec.x_in.facts(),
        .w_ab = spec.w_ab.facts(),
        .state_in = spec.state_in.facts(),
        .prev_pk = spec.prev_pk.facts(),
        .prev_pv = spec.prev_pv.facts(),
        .prev_pg = spec.prev_pg.facts(),
        .prev_conv_in = spec.prev_conv_in.facts(),
        .prev_acc = spec.prev_acc.facts(),
        .prev_path = spec.prev_path.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .req_table = spec.req_table.facts(),
        .state_out = spec.state_out.facts(),
        .cur_pk = spec.cur_pk.facts(),
        .cur_pv = spec.cur_pv.facts(),
        .cur_pg = spec.cur_pg.facts(),
        .cur_conv_in = spec.cur_conv_in.facts(),
        .x_rot = spec.x_rot.facts(),
    });
}

fn dispatchLazyVerifyRot(
    enc: *qs.Encoder,
    bundle: qs.KernelBundle,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: op_contract.Validated(common.Route, LazyVerifyPoolRotDims),
    spec: LazyVerifyPoolRotSpec,
) common.DispatchError!common.Route {
    const root = lazy_graphs.graph_gdn_lazy_verify_pool_tl4_fwht256_rot_bf16.single;
    try req_table.write(spec.req_table, spec.requests);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, LAZY_VERIFY_TG_THREADS);
    const p: lazy_graphs.LazyVerifyPoolRotParams = .{
        .m_tot = v.dims.m_tot,
        .prev_tl_cap = v.dims.prev_tl_cap,
        .flags = v.dims.flags,
        .k_dim = v.dims.k_dim,
        .qs_stride = v.dims.qs_stride,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    };
    try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.x_in, comptime common.bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.prev_pk, comptime common.bufSlot(root, "prev_pk"));
    try enc.setTensorReadOnly(spec.prev_pv, comptime common.bufSlot(root, "prev_pv"));
    try enc.setTensorReadOnly(spec.prev_pg, comptime common.bufSlot(root, "prev_pg"));
    try enc.setTensorReadOnly(spec.prev_conv_in, comptime common.bufSlot(root, "prev_conv_in"));
    try enc.setTensorReadOnly(spec.prev_acc, comptime common.bufSlot(root, "prev_acc"));
    try enc.setTensorReadOnly(spec.prev_path, comptime common.bufSlot(root, "prev_path"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.req_table, comptime common.bufSlot(root, "req_table"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setTensor(spec.cur_pk, comptime common.bufSlot(root, "cur_pk"));
    try enc.setTensor(spec.cur_pv, comptime common.bufSlot(root, "cur_pv"));
    try enc.setTensor(spec.cur_pg, comptime common.bufSlot(root, "cur_pg"));
    try enc.setTensor(spec.cur_conv_in, comptime common.bufSlot(root, "cur_conv_in"));
    try enc.setTensor(spec.x_rot, comptime common.bufSlot(root, "x_rot"));
    try enc.setValue(lazy_graphs.LazyVerifyPoolRotParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, SUPPORTED_HV / 2, v.dims.batch }, .{ 32, 8, 1 });
    return v.route;
}

pub fn encodeLazyVerifyPoolRot(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LazyVerifyPoolRotSpec,
) common.DispatchError!common.Route {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    var flags: u32 = 0;
    if (isSameStateTensor(spec.state_in, spec.state_out) != 0) flags |= lazy_graphs.LAZY_VERIFY_FLAG_INPLACE;
    if (spec.linear_prev_path) flags |= lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH;
    const facts = lazyVerifyRotFacts(spec);
    const v = try op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .z_off = spec.z_off,
        .eps = spec.eps,
        .flags = flags,
        .verify_shape = spec.verify_shape,
    });
    const bundle = lazyVerifyPoolRotBundle(v.dims.tl_bucket);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return dispatchLazyVerifyRot(enc, bundle, pso, &qs.FnConstants.none, v, spec);
}

pub fn encodeLazyVerifyPoolRotFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LazyVerifyPoolRotSpec,
) common.DispatchError!common.Route {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    var flags: u32 = 0;
    if (isSameStateTensor(spec.state_in, spec.state_out) != 0) flags |= lazy_graphs.LAZY_VERIFY_FLAG_INPLACE;
    if (spec.linear_prev_path) flags |= lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH;
    const facts = lazyVerifyRotFacts(spec);
    const v = try op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .z_off = spec.z_off,
        .eps = spec.eps,
        .flags = flags,
        .verify_shape = spec.verify_shape,
    });
    const fc = try buildLazyVerifyPoolRotFnConstants(.{
        .bucket = v.dims.tl_bucket,
        .k_dim = v.dims.k_dim,
        .qs_stride = v.dims.qs_stride,
        .z_off = v.dims.z_off,
        .z_stride = v.dims.z_stride,
        .eps_bits = v.dims.eps_bits,
    });
    const bundle = lazyVerifyPoolRotBundle(v.dims.tl_bucket);
    const pso = try cache.requireBundleFc(dev, bundle, &fc);
    return dispatchLazyVerifyRot(enc, bundle, pso, &fc, v, spec);
}

// ============================================================================
// 2. Pooled Lazy-Commit Verify — NaN-Safe INT8 Quantized Output (`xq`, `xs`)
// ============================================================================

pub const LazyVerifyPoolQuantArg = enum(u8) {
    qkv,
    x_in,
    w_ab,
    state_in,
    prev_pk,
    prev_pv,
    prev_pg,
    prev_conv_in,
    prev_acc,
    prev_path,
    conv_w,
    a_log,
    dt_bias,
    q_scale,
    k_scale,
    z_buf,
    norm_w,
    req_table,
    state_out,
    cur_pk,
    cur_pv,
    cur_pg,
    cur_conv_in,
    xq,
    xs,
};

pub const LazyVerifyPoolQuantDims = struct {
    base: LazyVerifyPoolRotDims,
    floor_s_bits: u32,
};

pub const LazyVerifyPoolQuantConfig = struct {
    requests: []const req_table.Request,
    verify_shape: LazyVerifyShape,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    eps: f32 = DEFAULT_EPS,
    scale_floor: f32 = DEFAULT_QUANT_SCALE_FLOOR,
    flags: u32 = 0,
};

pub const LazyVerifyPoolQuantSpec = struct {
    qkv: qs.Tensor,
    x_in: qs.Tensor,
    w_ab: qs.Tensor,
    state_in: qs.Tensor,
    prev_pk: qs.Tensor,
    prev_pv: qs.Tensor,
    prev_pg: qs.Tensor,
    prev_conv_in: qs.Tensor,
    prev_acc: qs.Tensor,
    prev_path: qs.Tensor,
    conv_w: qs.Tensor,
    a_log: qs.Tensor,
    dt_bias: qs.Tensor,
    q_scale: qs.Tensor,
    k_scale: qs.Tensor,
    z_buf: qs.Tensor,
    norm_w: qs.Tensor,
    req_table: qs.Tensor,
    state_out: qs.Tensor,
    cur_pk: qs.Tensor,
    cur_pv: qs.Tensor,
    cur_pg: qs.Tensor,
    cur_conv_in: qs.Tensor,
    xq: qs.Tensor,
    xs: qs.Tensor,
    requests: []const req_table.Request,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    eps: f32 = DEFAULT_EPS,
    scale_floor: f32 = DEFAULT_QUANT_SCALE_FLOOR,
    /// When true, previous-round accepted paths are linear (`0, 1, ..., prev_L-1`, e.g. DFlash2 /
    /// MTP linear drafts): skips dependent device `prev_path[]` reads during lazy commit.
    /// Caller promise the kernel cannot check: passing a branching tree with `linear_prev_path = true`
    /// silently commits the wrong rows. Set only from the single round planner that knows chain
    /// vs tree (DFlash2 tree rounds are NOT linear), never as a default at a call site.
    linear_prev_path: bool = false,
    /// Required: linear verify rows only; passing `.tree` is refused fail-closed (`error.InvalidShape`).
    verify_shape: LazyVerifyShape,
};

pub const LazyVerifyPoolQuantFcKey = struct {
    bucket: LazyVerifyTlBucket = .tl4,
    k_dim: u32 = SUPPORTED_K_DIM,
    qs_stride: u32 = graphs.SUPPORTED_QKV_STRIDE,
    z_off: u32 = graphs.SUPPORTED_Z_OFF,
    z_stride: u32 = graphs.SUPPORTED_Z_STRIDE,
    eps_bits: u32 = @bitCast(DEFAULT_EPS),
    floor_s_bits: u32 = @bitCast(DEFAULT_QUANT_SCALE_FLOOR),
};

fn validateLazyVerifyQuantDims(
    facts: *const op_contract.Facts(LazyVerifyPoolQuantArg),
    cfg: LazyVerifyPoolQuantConfig,
) op_contract.Error!op_contract.Need(LazyVerifyPoolQuantArg, LazyVerifyPoolQuantDims) {
    if (!std.math.isFinite(cfg.scale_floor) or cfg.scale_floor <= 0.0) return error.InvalidShape;
    const base = try validateCommonLazyVerify(
        LazyVerifyPoolQuantArg,
        facts,
        cfg.requests,
        cfg.z_off,
        cfg.eps,
        cfg.flags,
        cfg.verify_shape,
    );

    const xq = facts.get(.xq) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xq.shape[0]) != base.m_tot or
        try op_contract.checkedPosDimU32(xq.shape[1]) != SUPPORTED_ROW_DIM)
    {
        return error.InvalidShape;
    }
    const xs = facts.get(.xs) orelse return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(xs.shape[0]) != SUPPORTED_FWHT_BLOCKS or
        try op_contract.checkedPosDimU32(xs.shape[1]) != base.m_tot)
    {
        return error.InvalidShape;
    }

    const p64: u64 = base.places;
    const m64: u64 = base.m_tot;
    const prev_tl: u64 = base.prev_tl_cap;
    const cur_tl: u64 = base.tl_bucket.maxTl();
    const state_elems: u64 = p64 * SUPPORTED_HV * SUPPORTED_DV * SUPPORTED_DK;
    return .{
        .dims = .{ .base = base, .floor_s_bits = @bitCast(cfg.scale_floor) },
        .elems = .init(.{
            .qkv = try op_contract.checkedMulU64(m64, base.qs_stride),
            .x_in = try op_contract.checkedMulU64(m64, base.k_dim),
            .w_ab = @as(u64, base.k_dim) * 2 * SUPPORTED_HV,
            .state_in = state_elems,
            .prev_pk = p64 * prev_tl * SUPPORTED_HK * SUPPORTED_DK,
            .prev_pv = p64 * prev_tl * SUPPORTED_HV * SUPPORTED_DV,
            .prev_pg = p64 * prev_tl * SUPPORTED_HV * 2,
            .prev_conv_in = p64 * (3 + prev_tl) * SUPPORTED_CONV_DIM,
            .prev_acc = p64,
            .prev_path = p64 * prev_tl,
            .conv_w = @as(u64, SUPPORTED_CONV_DIM) * 4,
            .a_log = SUPPORTED_HV,
            .dt_bias = SUPPORTED_HV,
            .q_scale = 1,
            .k_scale = 1,
            .z_buf = try op_contract.checkedMulU64(m64, base.z_stride),
            .norm_w = SUPPORTED_DV,
            .req_table = @as(u64, base.batch) * req_table.WORDS,
            .state_out = state_elems,
            .cur_pk = p64 * cur_tl * SUPPORTED_HK * SUPPORTED_DK,
            .cur_pv = p64 * cur_tl * SUPPORTED_HV * SUPPORTED_DV,
            .cur_pg = p64 * cur_tl * SUPPORTED_HV * 2,
            .cur_conv_in = p64 * (3 + cur_tl) * SUPPORTED_CONV_DIM,
            .xq = m64 * SUPPORTED_ROW_DIM,
            .xs = @as(u64, SUPPORTED_FWHT_BLOCKS) * m64,
        }),
    };
}

pub const LAZY_VERIFY_POOL_QUANT_CONTRACT: op_contract.OpContract(
    LazyVerifyPoolQuantArg,
    common.Route,
    LazyVerifyPoolQuantConfig,
    LazyVerifyPoolQuantDims,
) = .{
    .args = .init(.{
        .qkv = roArg(op_contract.Rank.exact(2), DT_BF16),
        .x_in = roArg(op_contract.Rank.exact(2), DT_BF16),
        .w_ab = roArg(op_contract.Rank.exact(2), DT_BF16),
        .state_in = roArg(op_contract.Rank.exact(4), DT_BF16),
        .prev_pk = roArg(op_contract.Rank.exact(4), DT_BF16),
        .prev_pv = roArg(op_contract.Rank.exact(4), DT_BF16),
        .prev_pg = roArg(op_contract.Rank.exact(4), DT_F32),
        .prev_conv_in = roArg(op_contract.Rank.exact(3), DT_BF16),
        .prev_acc = roArg(op_contract.Rank.exact(1), DT_I32),
        .prev_path = roArg(op_contract.Rank.exact(2), DT_I32),
        .conv_w = roArg(op_contract.Rank.exact(2), DT_BF16),
        .a_log = roArg(op_contract.Rank.exact(1), DT_BF16),
        .dt_bias = roArg(op_contract.Rank.exact(1), DT_BF16),
        .q_scale = roArg(op_contract.Rank.exact(1), DT_BF16),
        .k_scale = roArg(op_contract.Rank.exact(1), DT_BF16),
        .z_buf = roArg(op_contract.Rank.exact(2), DT_BF16),
        .norm_w = roArg(op_contract.Rank.exact(1), DT_BF16),
        .req_table = roArg(op_contract.Rank.exact(2), DT_U32),
        .state_out = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = DT_BF16,
            .dtype_as = @backingInt(LazyVerifyPoolQuantArg.state_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = @backingInt(LazyVerifyPoolQuantArg.state_in),
        },
        .cur_pk = woArg(op_contract.Rank.exact(4), DT_BF16),
        .cur_pv = woArg(op_contract.Rank.exact(4), DT_BF16),
        .cur_pg = woArg(op_contract.Rank.exact(4), DT_F32),
        .cur_conv_in = woArg(op_contract.Rank.exact(3), DT_BF16),
        .xq = woArg(op_contract.Rank.exact(2), DT_I8),
        .xs = woArg(op_contract.Rank.exact(2), DT_F32),
    }),
    .kernels = .init(.{
        .metal = &.{
            gen.gdn_lazy_verify_pool_tl4_fwht256_quant_bf16_metal_fn,
            gen.gdn_lazy_verify_pool_tl8_fwht256_quant_bf16_metal_fn,
        },
    }),
    .dims = validateLazyVerifyQuantDims,
};

pub fn buildLazyVerifyPoolQuantFnConstants(key: LazyVerifyPoolQuantFcKey) qs.Error!qs.FnConstants {
    var fc = qs.FnConstants.none;
    switch (key.bucket) {
        .tl4 => {
            const root = lazy_graphs.graph_gdn_lazy_verify_pool_tl4_fwht256_quant_bf16.single;
            try fusion.params.putFnConst(root, "k_dim", &fc, key.k_dim);
            try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
            try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
            try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
            try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
            try fusion.params.putFnConst(root, "floor_s_bits", &fc, key.floor_s_bits);
        },
        .tl8 => {
            const root = lazy_graphs.graph_gdn_lazy_verify_pool_tl8_fwht256_quant_bf16.single;
            try fusion.params.putFnConst(root, "k_dim", &fc, key.k_dim);
            try fusion.params.putFnConst(root, "qs_stride", &fc, key.qs_stride);
            try fusion.params.putFnConst(root, "z_off", &fc, key.z_off);
            try fusion.params.putFnConst(root, "z_stride", &fc, key.z_stride);
            try fusion.params.putFnConst(root, "eps_bits", &fc, key.eps_bits);
            try fusion.params.putFnConst(root, "floor_s_bits", &fc, key.floor_s_bits);
        },
    }
    return fc;
}

pub fn prewarmLazyVerifyPoolQuantFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    key: LazyVerifyPoolQuantFcKey,
) common.DispatchError!qs.Pipeline {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    if (key.k_dim != SUPPORTED_K_DIM) return error.InvalidShape;
    if (!isServedQsStride(key.qs_stride)) return error.InvalidShape;
    if ((key.z_off & 3) != 0 or (key.z_stride & 3) != 0) return error.InvalidShape;
    if (@as(u64, key.z_stride) < @as(u64, key.z_off) + @as(u64, SUPPORTED_ROW_DIM)) return error.InvalidShape;
    const eps: f32 = @bitCast(key.eps_bits);
    if (!std.math.isFinite(eps) or eps < 0.0) return error.InvalidShape;
    const floor_s: f32 = @bitCast(key.floor_s_bits);
    if (!std.math.isFinite(floor_s) or floor_s <= 0.0) return error.InvalidShape;
    const fc = try buildLazyVerifyPoolQuantFnConstants(key);
    const pso = try fc_pipeline.compileStaticFc(dev, cache, lazyVerifyPoolQuantBundle(key.bucket), &fc);
    if (pso.simd_width != SIMD_WIDTH or pso.max_tg_threads < LAZY_VERIFY_TG_THREADS) return error.OccupancyFloorFailed;
    return pso;
}

fn lazyVerifyQuantFacts(spec: LazyVerifyPoolQuantSpec) op_contract.Facts(LazyVerifyPoolQuantArg) {
    return .init(.{
        .qkv = spec.qkv.facts(),
        .x_in = spec.x_in.facts(),
        .w_ab = spec.w_ab.facts(),
        .state_in = spec.state_in.facts(),
        .prev_pk = spec.prev_pk.facts(),
        .prev_pv = spec.prev_pv.facts(),
        .prev_pg = spec.prev_pg.facts(),
        .prev_conv_in = spec.prev_conv_in.facts(),
        .prev_acc = spec.prev_acc.facts(),
        .prev_path = spec.prev_path.facts(),
        .conv_w = spec.conv_w.facts(),
        .a_log = spec.a_log.facts(),
        .dt_bias = spec.dt_bias.facts(),
        .q_scale = spec.q_scale.facts(),
        .k_scale = spec.k_scale.facts(),
        .z_buf = spec.z_buf.facts(),
        .norm_w = spec.norm_w.facts(),
        .req_table = spec.req_table.facts(),
        .state_out = spec.state_out.facts(),
        .cur_pk = spec.cur_pk.facts(),
        .cur_pv = spec.cur_pv.facts(),
        .cur_pg = spec.cur_pg.facts(),
        .cur_conv_in = spec.cur_conv_in.facts(),
        .xq = spec.xq.facts(),
        .xs = spec.xs.facts(),
    });
}

fn dispatchLazyVerifyQuant(
    enc: *qs.Encoder,
    bundle: qs.KernelBundle,
    pso: qs.Pipeline,
    expected_fc: *const qs.FnConstants,
    v: op_contract.Validated(common.Route, LazyVerifyPoolQuantDims),
    spec: LazyVerifyPoolQuantSpec,
) common.DispatchError!common.Route {
    const root = lazy_graphs.graph_gdn_lazy_verify_pool_tl4_fwht256_quant_bf16.single;
    try req_table.write(spec.req_table, spec.requests);
    try fc_pipeline.bindChecked(enc, v.ticket(), bundle, pso, expected_fc, LAZY_VERIFY_TG_THREADS);
    const p: lazy_graphs.LazyVerifyPoolQuantParams = .{
        .m_tot = v.dims.base.m_tot,
        .prev_tl_cap = v.dims.base.prev_tl_cap,
        .flags = v.dims.base.flags,
        .k_dim = v.dims.base.k_dim,
        .qs_stride = v.dims.base.qs_stride,
        .z_off = v.dims.base.z_off,
        .z_stride = v.dims.base.z_stride,
        .eps_bits = v.dims.base.eps_bits,
        .floor_s_bits = v.dims.floor_s_bits,
    };
    try enc.setTensorReadOnly(spec.qkv, comptime common.bufSlot(root, "qkv"));
    try enc.setTensorReadOnly(spec.x_in, comptime common.bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(spec.w_ab, comptime common.bufSlot(root, "w_ab"));
    try enc.setTensorReadOnly(spec.state_in, comptime common.bufSlot(root, "state_in"));
    try enc.setTensorReadOnly(spec.prev_pk, comptime common.bufSlot(root, "prev_pk"));
    try enc.setTensorReadOnly(spec.prev_pv, comptime common.bufSlot(root, "prev_pv"));
    try enc.setTensorReadOnly(spec.prev_pg, comptime common.bufSlot(root, "prev_pg"));
    try enc.setTensorReadOnly(spec.prev_conv_in, comptime common.bufSlot(root, "prev_conv_in"));
    try enc.setTensorReadOnly(spec.prev_acc, comptime common.bufSlot(root, "prev_acc"));
    try enc.setTensorReadOnly(spec.prev_path, comptime common.bufSlot(root, "prev_path"));
    try enc.setTensorReadOnly(spec.conv_w, comptime common.bufSlot(root, "conv_w"));
    try enc.setTensorReadOnly(spec.a_log, comptime common.bufSlot(root, "a_log"));
    try enc.setTensorReadOnly(spec.dt_bias, comptime common.bufSlot(root, "dt_bias"));
    try enc.setTensorReadOnly(spec.q_scale, comptime common.bufSlot(root, "q_scale"));
    try enc.setTensorReadOnly(spec.k_scale, comptime common.bufSlot(root, "k_scale"));
    try enc.setTensorReadOnly(spec.z_buf, comptime common.bufSlot(root, "z_buf"));
    try enc.setTensorReadOnly(spec.norm_w, comptime common.bufSlot(root, "norm_w"));
    try enc.setTensorReadOnly(spec.req_table, comptime common.bufSlot(root, "req_table"));
    try enc.setTensor(spec.state_out, comptime common.bufSlot(root, "state_out"));
    try enc.setTensor(spec.cur_pk, comptime common.bufSlot(root, "cur_pk"));
    try enc.setTensor(spec.cur_pv, comptime common.bufSlot(root, "cur_pv"));
    try enc.setTensor(spec.cur_pg, comptime common.bufSlot(root, "cur_pg"));
    try enc.setTensor(spec.cur_conv_in, comptime common.bufSlot(root, "cur_conv_in"));
    try enc.setTensor(spec.xq, comptime common.bufSlot(root, "xq"));
    try enc.setTensor(spec.xs, comptime common.bufSlot(root, "xs"));
    try enc.setValue(lazy_graphs.LazyVerifyPoolQuantParams, &p, comptime common.paramsSlot(root));
    try enc.launchThreadgroups(v.ticket(), .{ 1, SUPPORTED_HV / 2, v.dims.base.batch }, .{ 32, 8, 1 });
    return v.route;
}

pub fn encodeLazyVerifyPoolQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LazyVerifyPoolQuantSpec,
) common.DispatchError!common.Route {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    var flags: u32 = 0;
    if (isSameStateTensor(spec.state_in, spec.state_out) != 0) flags |= lazy_graphs.LAZY_VERIFY_FLAG_INPLACE;
    if (spec.linear_prev_path) flags |= lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH;
    const facts = lazyVerifyQuantFacts(spec);
    const v = try op_contract.validate(&LAZY_VERIFY_POOL_QUANT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .z_off = spec.z_off,
        .eps = spec.eps,
        .scale_floor = spec.scale_floor,
        .flags = flags,
        .verify_shape = spec.verify_shape,
    });
    const bundle = lazyVerifyPoolQuantBundle(v.dims.base.tl_bucket);
    const pso = try cache.getOrCompileBundle(dev, bundle);
    return dispatchLazyVerifyQuant(enc, bundle, pso, &qs.FnConstants.none, v, spec);
}

pub fn encodeLazyVerifyPoolQuantFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    spec: LazyVerifyPoolQuantSpec,
) common.DispatchError!common.Route {
    if (dev.vt.kind != .metal) return error.UnsupportedOperation;
    var flags: u32 = 0;
    if (isSameStateTensor(spec.state_in, spec.state_out) != 0) flags |= lazy_graphs.LAZY_VERIFY_FLAG_INPLACE;
    if (spec.linear_prev_path) flags |= lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH;
    const facts = lazyVerifyQuantFacts(spec);
    const v = try op_contract.validate(&LAZY_VERIFY_POOL_QUANT_CONTRACT, .metal, &facts, .{
        .requests = spec.requests,
        .z_off = spec.z_off,
        .eps = spec.eps,
        .scale_floor = spec.scale_floor,
        .flags = flags,
        .verify_shape = spec.verify_shape,
    });
    const fc = try buildLazyVerifyPoolQuantFnConstants(.{
        .bucket = v.dims.base.tl_bucket,
        .k_dim = v.dims.base.k_dim,
        .qs_stride = v.dims.base.qs_stride,
        .z_off = v.dims.base.z_off,
        .z_stride = v.dims.base.z_stride,
        .eps_bits = v.dims.base.eps_bits,
        .floor_s_bits = v.dims.floor_s_bits,
    });
    const bundle = lazyVerifyPoolQuantBundle(v.dims.base.tl_bucket);
    const pso = try cache.requireBundleFc(dev, bundle, &fc);
    return dispatchLazyVerifyQuant(enc, bundle, pso, &fc, v, spec);
}

// ============================================================================
// Host Unit & Fail-Closed Refusal Tests
// ============================================================================

fn validRotFacts(places: usize, batch: usize, m_tot: usize, prev_tl: usize, cur_tl: usize) op_contract.Facts(LazyVerifyPoolRotArg) {
    return .init(.{
        .qkv = common.makeFakeFacts(&.{ m_tot, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .x_in = common.makeFakeFacts(&.{ m_tot, SUPPORTED_K_DIM }, .bfloat16, 2),
        .w_ab = common.makeFakeFacts(&.{ SUPPORTED_K_DIM, 2 * SUPPORTED_HV }, .bfloat16, 3),
        .state_in = common.makeFakeFacts(&.{ places, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 4),
        .prev_pk = common.makeFakeFacts(&.{ places, prev_tl, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 5),
        .prev_pv = common.makeFakeFacts(&.{ places, prev_tl, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 6),
        .prev_pg = common.makeFakeFacts(&.{ places, prev_tl, SUPPORTED_HV, 2 }, .float32, 7),
        .prev_conv_in = common.makeFakeFacts(&.{ places, 3 + prev_tl, SUPPORTED_CONV_DIM }, .bfloat16, 8),
        .prev_acc = common.makeFakeFacts(&.{places}, .int32, 9),
        .prev_path = common.makeFakeFacts(&.{ places, prev_tl }, .int32, 10),
        .conv_w = common.makeFakeFacts(&.{ SUPPORTED_CONV_DIM, 4 }, .bfloat16, 11),
        .a_log = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 12),
        .dt_bias = common.makeFakeFacts(&.{SUPPORTED_HV}, .bfloat16, 13),
        .q_scale = common.makeFakeFacts(&.{1}, .bfloat16, 14),
        .k_scale = common.makeFakeFacts(&.{1}, .bfloat16, 15),
        .z_buf = common.makeFakeFacts(&.{ m_tot, graphs.SUPPORTED_QKV_STRIDE }, .bfloat16, 1),
        .norm_w = common.makeFakeFacts(&.{SUPPORTED_DV}, .bfloat16, 17),
        .req_table = common.makeFakeFacts(&.{ batch, req_table.WORDS }, .uint32, 18),
        .state_out = common.makeFakeFacts(&.{ places, SUPPORTED_HV, SUPPORTED_DV, SUPPORTED_DK }, .bfloat16, 19),
        .cur_pk = common.makeFakeFacts(&.{ places, cur_tl, SUPPORTED_HK, SUPPORTED_DK }, .bfloat16, 20),
        .cur_pv = common.makeFakeFacts(&.{ places, cur_tl, SUPPORTED_HV, SUPPORTED_DV }, .bfloat16, 21),
        .cur_pg = common.makeFakeFacts(&.{ places, cur_tl, SUPPORTED_HV, 2 }, .float32, 22),
        .cur_conv_in = common.makeFakeFacts(&.{ places, 3 + cur_tl, SUPPORTED_CONV_DIM }, .bfloat16, 23),
        .x_rot = common.makeFakeFacts(&.{ m_tot, SUPPORTED_ROW_DIM }, .bfloat16, 24),
    });
}

test "lazy_verify_dispatch: bucket selection, contract validation, aliasing & fail-closed refusals" {
    try std.testing.expectEqual(LazyVerifyTlBucket.tl4, try selectLazyVerifyTlBucket(1));
    try std.testing.expectEqual(LazyVerifyTlBucket.tl4, try selectLazyVerifyTlBucket(4));
    try std.testing.expectEqual(LazyVerifyTlBucket.tl8, try selectLazyVerifyTlBucket(5));
    try std.testing.expectEqual(LazyVerifyTlBucket.tl8, try selectLazyVerifyTlBucket(8));
    try std.testing.expectError(error.InvalidShape, selectLazyVerifyTlBucket(0));
    try std.testing.expectError(error.InvalidShape, selectLazyVerifyTlBucket(9));

    const reqs = [_]req_table.Request{
        .{ .place = 3, .row0 = 0, .rows = 4, .pos = 10 },
        .{ .place = 0, .row0 = 4, .rows = 2, .pos = 20 },
    };
    const f4 = validRotFacts(4, 2, 6, 4, 4);
    const v4 = try op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f4, .{ .requests = &reqs, .verify_shape = .linear, .flags = 0 });
    try std.testing.expectEqual(LazyVerifyTlBucket.tl4, v4.dims.tl_bucket);

    // Exact in-place `state_out == state_in` accepted by OpContract `.in_place_with`
    var f_ip = f4;
    f_ip.set(.state_out, f4.get(.state_in).?);
    const v_ip = try op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f_ip, .{
        .requests = &reqs,
        .verify_shape = .linear,
        .flags = lazy_graphs.LAZY_VERIFY_FLAG_INPLACE | lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH,
    });
    try std.testing.expectEqual(lazy_graphs.LAZY_VERIFY_FLAG_INPLACE | lazy_graphs.LAZY_VERIFY_FLAG_LINEAR_PREV_PATH, v_ip.dims.flags);
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f4, .{ .requests = &reqs, .verify_shape = .linear, .flags = 4 }),
    );

    // Overlapping `cur_pk == prev_pk` refused fail-closed by OpContract aliasing check!
    var f_alias = f4;
    f_alias.set(.cur_pk, f4.get(.prev_pk).?);
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f_alias, .{ .requests = &reqs, .verify_shape = .linear }),
    );

    // Request rows exceeding cur_tl bucket (5 > 4)
    const too_wide = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 5, .pos = 0 }};
    const f_one = validRotFacts(4, 1, 6, 4, 4);
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f_one, .{ .requests = &too_wide, .verify_shape = .linear }),
    );
    // Duplicate place refused
    const dup = [_]req_table.Request{
        .{ .place = 1, .row0 = 0, .rows = 2, .pos = 0 },
        .{ .place = 1, .row0 = 2, .rows = 2, .pos = 0 },
    };
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f4, .{ .requests = &dup, .verify_shape = .linear }),
    );
    // prev_tl_cap > 16 refused
    const f_bad_prev = validRotFacts(4, 2, 6, 17, 4);
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f_bad_prev, .{ .requests = &reqs, .verify_shape = .linear }),
    );
    // cur_tl_cap not in {4, 8} refused
    const f_bad_cur = validRotFacts(4, 2, 6, 4, 6);
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f_bad_cur, .{ .requests = &reqs, .verify_shape = .linear }),
    );
    // Non-finite eps refused
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f4, .{ .requests = &reqs, .verify_shape = .linear, .eps = std.math.nan(f32) }),
    );
    // Tree verify refused fail-closed (linear verify rows only)
    try std.testing.expectError(
        error.InvalidShape,
        op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f4, .{ .requests = &reqs, .verify_shape = .tree }),
    );
    // TL8 accepted
    const reqs8 = [_]req_table.Request{.{ .place = 0, .row0 = 0, .rows = 8, .pos = 0 }};
    const f8 = validRotFacts(2, 1, 8, 8, 8);
    const v8 = try op_contract.validate(&LAZY_VERIFY_POOL_ROT_CONTRACT, .metal, &f8, .{ .requests = &reqs8, .verify_shape = .linear });
    try std.testing.expectEqual(LazyVerifyTlBucket.tl8, v8.dims.tl_bucket);
}
