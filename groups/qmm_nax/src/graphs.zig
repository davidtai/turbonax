// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graph definitions for `turbonax_qmm_nax` (Package B quantized matmuls):
//!   - `VqmmNaxM16Core` (8 graphs)
//!   - `QmvNax2NarrowCore` (3 graphs)
//!   - `Qmm2bInt8QuantCore` (2 graphs)
//!   - `Qmm2bInt8RotqCore` (2 graphs)
//!   - `Qmm2bInt8GemmCore` (8 graphs)
//!   - `LaneQmmNarrowCore` (24 graphs)
//!   - `LaneQmmCoopCore` (12 graphs)
//!   - `LaneQmmTiledPrefillCore` (8 graphs)
//!   - `LaneQmmInt8QuantCore` (2 graphs)
//!   - `LaneQmmInt8PrefillCore` (3 graphs)

const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;

const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };

const ALL_DTYPES = [_]c.DType{ .float32, .bfloat16, .float16, .int8, .uint32 };
const ALL_QUANTS = [_]c.QuantFormat{ .bf16, .fp16 };
const ALL_VT: c.ValueTypeSet = .{ .dtypes = &ALL_DTYPES, .quants = &ALL_QUANTS };
const ALL_ADDR: c.AddrSpaceSet = .{ .device_global = true, .constant = true, .threadgroup = false };
const ALL_DOMAINS: c.IndexDomainSet = .{
    .element = true,
    .row = true,
    .col = true,
    .block = true,
    .group = true,
    .tile = true,
    .flat_param = true,
    .indexed_list = false,
    .mask = false,
    .stencil_state = false,
};

const CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 10,
};

const METAL_ONLY: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const TILES_STD = [_]c.TileShape{
    .{ .m = 16, .n = 32, .k = 16 },
    .{ .m = 32, .n = 32, .k = 32 },
    .{ .m = 64, .n = 64, .k = 64 },
};

const FULL_CTX: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

fn refStub(comptime name: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(name);
        }
    }.run;
}

fn makeLoaderNode(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime hdr: []const u8,
    comptime vt: c.ValueType,
    comptime ops: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILES_STD,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = FULL_CTX,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 16,
            .cpp_symbol = sym,
            .cpp_header = hdr,
        },
        refStub(sym),
        METAL_ONLY,
        null,
        null,
    );
}

fn makeStoreNode(
    comptime id: []const u8,
    comptime sym: []const u8,
    comptime hdr: []const u8,
    comptime out_vt: c.ValueType,
    comptime ops: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = &TILES_STD,
            .type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = ops,
            .needs_context = FULL_CTX,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 16,
            .cpp_symbol = sym,
            .cpp_header = hdr,
        },
        refStub(sym),
        METAL_ONLY,
        null,
        null,
    );
}

fn makeMapGraph(
    comptime id: []const u8,
    comptime core_sym: []const u8,
    comptime core_hdr: []const u8,
    comptime in_vt: c.ValueType,
    comptime out_vt: c.ValueType,
    comptime core_ops: []const c.OperandDecl,
    comptime smem_bytes: u32,
    comptime loader: *const tree.KernelNode,
    comptime store: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .tile_2d,
                    .supported_tiles = &TILES_STD,
                    .type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = core_ops,
                    .needs_context = FULL_CTX,
                    .load_schedule = .default,
                    .block_m = 16,
                    .block_k = 16,
                    .cpp_symbol = core_sym,
                    .cpp_header = core_hdr,
                },
                CONSTRAINTS,
                smem_bytes,
                refStub(core_sym),
                METAL_ONLY,
                .{ .in = loader, .store = store },
                .{
                    .in = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILES_STD,
                        .accepted_type_pairs = &.{.{ .in = in_vt, .out = in_vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = FULL_CTX,
                        .operand_constraints = CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                    .store = .{
                        .accepted_granularity = .tile_2d,
                        .accepted_tiles = &TILES_STD,
                        .accepted_type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
                        .accepted_width_ratio = RATIO_1_1,
                        .accepted_transforms = c.TransformSet.only_none,
                        .available_context = FULL_CTX,
                        .operand_constraints = CONSTRAINTS,
                        .supports_load_before_prologue = false,
                    },
                },
            ),
        },
    };
}

// ── 1. VqmmNaxM16Core (8 graphs) ────────────────────────────────────────────

const VQMM_HDR = "qmm_nax/vqmm_nax_m16_core.qkh.hpp";
pub const VQMM_SMEM_BYTES: u32 = 8 * (16 * 32 * 2 + 16 * 32 * 4); // 24,576 B

fn vqmmInOps(comptime vt: c.ValueType) [4]c.OperandDecl {
    return .{
        .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "scales", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "biases", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    };
}
const VQMM_IN_BF16 = vqmmInOps(VT_BF16);
const VQMM_IN_F16 = vqmmInOps(VT_F16);
const VQMM_OUT_BF16 = [_]c.OperandDecl{
    .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const VQMM_OUT_F16 = [_]c.OperandDecl{
    .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const VQMM_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "gs_shift", .spec = .scalar_u32, .required = true },
};

const vqmm_ld_b4_bf16 = makeLoaderNode("vqmm_ld_b4_bf16", "VqmmBits4Loader", VQMM_HDR, VT_BF16, &VQMM_IN_BF16);
const vqmm_ld_b5_bf16 = makeLoaderNode("vqmm_ld_b5_bf16", "VqmmBits5Loader", VQMM_HDR, VT_BF16, &VQMM_IN_BF16);
const vqmm_ld_b6_bf16 = makeLoaderNode("vqmm_ld_b6_bf16", "VqmmBits6Loader", VQMM_HDR, VT_BF16, &VQMM_IN_BF16);
const vqmm_ld_b8_bf16 = makeLoaderNode("vqmm_ld_b8_bf16", "VqmmBits8Loader", VQMM_HDR, VT_BF16, &VQMM_IN_BF16);
const vqmm_ld_b4_f16 = makeLoaderNode("vqmm_ld_b4_f16", "VqmmBits4Loader", VQMM_HDR, VT_F16, &VQMM_IN_F16);
const vqmm_ld_b5_f16 = makeLoaderNode("vqmm_ld_b5_f16", "VqmmBits5Loader", VQMM_HDR, VT_F16, &VQMM_IN_F16);
const vqmm_ld_b6_f16 = makeLoaderNode("vqmm_ld_b6_f16", "VqmmBits6Loader", VQMM_HDR, VT_F16, &VQMM_IN_F16);
const vqmm_ld_b8_f16 = makeLoaderNode("vqmm_ld_b8_f16", "VqmmBits8Loader", VQMM_HDR, VT_F16, &VQMM_IN_F16);
const vqmm_st_bf16 = makeStoreNode("vqmm_st_bf16", "VqmmStoreBf16", VQMM_HDR, VT_BF16, &VQMM_OUT_BF16);
const vqmm_st_f16 = makeStoreNode("vqmm_st_f16", "VqmmStoreF16", VQMM_HDR, VT_F16, &VQMM_OUT_F16);

pub const graph_vqmm_nax_m16_b4_bf16 = makeMapGraph("vqmm_nax_m16_b4_bf16", "VqmmNaxM16Core", VQMM_HDR, VT_BF16, VT_BF16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b4_bf16, &vqmm_st_bf16);
pub const graph_vqmm_nax_m16_b5_bf16 = makeMapGraph("vqmm_nax_m16_b5_bf16", "VqmmNaxM16Core", VQMM_HDR, VT_BF16, VT_BF16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b5_bf16, &vqmm_st_bf16);
pub const graph_vqmm_nax_m16_b6_bf16 = makeMapGraph("vqmm_nax_m16_b6_bf16", "VqmmNaxM16Core", VQMM_HDR, VT_BF16, VT_BF16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b6_bf16, &vqmm_st_bf16);
pub const graph_vqmm_nax_m16_b8_bf16 = makeMapGraph("vqmm_nax_m16_b8_bf16", "VqmmNaxM16Core", VQMM_HDR, VT_BF16, VT_BF16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b8_bf16, &vqmm_st_bf16);
pub const graph_vqmm_nax_m16_b4_f16 = makeMapGraph("vqmm_nax_m16_b4_f16", "VqmmNaxM16Core", VQMM_HDR, VT_F16, VT_F16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b4_f16, &vqmm_st_f16);
pub const graph_vqmm_nax_m16_b5_f16 = makeMapGraph("vqmm_nax_m16_b5_f16", "VqmmNaxM16Core", VQMM_HDR, VT_F16, VT_F16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b5_f16, &vqmm_st_f16);
pub const graph_vqmm_nax_m16_b6_f16 = makeMapGraph("vqmm_nax_m16_b6_f16", "VqmmNaxM16Core", VQMM_HDR, VT_F16, VT_F16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b6_f16, &vqmm_st_f16);
pub const graph_vqmm_nax_m16_b8_f16 = makeMapGraph("vqmm_nax_m16_b8_f16", "VqmmNaxM16Core", VQMM_HDR, VT_F16, VT_F16, &VQMM_CORE_OPS, VQMM_SMEM_BYTES, &vqmm_ld_b8_f16, &vqmm_st_f16);

pub const VqmmNaxM16Params = params.HostParamsType(graph_vqmm_nax_m16_b4_bf16.single);

// ── 2. QmvNax2NarrowCore (3 graphs) ─────────────────────────────────────────

const QMV2_HDR = "qmm_nax/qmv_nax2_narrow_core.qkh.hpp";
pub const QMV2_SMEM_BYTES: u32 = 2 * 16 * 32 * 4; // 4,096 B

const QMV2_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
};

const qmv2_ld_f16_hdq = makeLoaderNode("qmv2_ld_f16_hdq", "QmvNax2F16HdqLoader", QMV2_HDR, VT_F16, &VQMM_IN_F16);
const qmv2_ld_f16_f32dq = makeLoaderNode("qmv2_ld_f16_f32dq", "QmvNax2F16F32dqLoader", QMV2_HDR, VT_F16, &VQMM_IN_F16);
const qmv2_ld_bf16 = makeLoaderNode("qmv2_ld_bf16", "QmvNax2Bf16Loader", QMV2_HDR, VT_BF16, &VQMM_IN_BF16);
const qmv2_st_f16 = makeStoreNode("qmv2_st_f16", "QmvNax2StoreF16", QMV2_HDR, VT_F16, &VQMM_OUT_F16);
const qmv2_st_bf16 = makeStoreNode("qmv2_st_bf16", "QmvNax2StoreBf16", QMV2_HDR, VT_BF16, &VQMM_OUT_BF16);

pub const graph_qmv_nax2_narrow_f16_hdq = makeMapGraph("qmv_nax2_narrow_f16_hdq", "QmvNax2NarrowCore", QMV2_HDR, VT_F16, VT_F16, &QMV2_CORE_OPS, QMV2_SMEM_BYTES, &qmv2_ld_f16_hdq, &qmv2_st_f16);
pub const graph_qmv_nax2_narrow_f16_f32dq = makeMapGraph("qmv_nax2_narrow_f16_f32dq", "QmvNax2NarrowCore", QMV2_HDR, VT_F16, VT_F16, &QMV2_CORE_OPS, QMV2_SMEM_BYTES, &qmv2_ld_f16_f32dq, &qmv2_st_f16);
pub const graph_qmv_nax2_narrow_bf16 = makeMapGraph("qmv_nax2_narrow_bf16", "QmvNax2NarrowCore", QMV2_HDR, VT_BF16, VT_BF16, &QMV2_CORE_OPS, QMV2_SMEM_BYTES, &qmv2_ld_bf16, &qmv2_st_bf16);

pub const QmvNax2Params = params.HostParamsType(graph_qmv_nax2_narrow_f16_hdq.single);

// ── 3. Qmm2bInt8QuantCore / Qmm2bInt8RotqCore / Qmm2bInt8GemmCore (12 graphs)

const Q2I8_QUANT_HDR = "qmm_nax/qmm_2b_int8_quant_core.qkh.hpp";
const Q2I8_ROTQ_HDR = "qmm_nax/qmm_2b_int8_rotq_core.qkh.hpp";
const Q2I8_GEMM_HDR = "qmm_nax/qmm_2b_int8_gemm_core.qkh.hpp";
pub const Q2I8_ROTQ_SMEM_BYTES: u32 = 1024 * 4; // 4,096 B

const Q2I8_QUANT_IN_F16 = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const Q2I8_QUANT_IN_BF16 = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const Q2I8_ROTQ_IN_F16 = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "signs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const Q2I8_ROTQ_IN_BF16 = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "signs", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const Q2I8_QUANT_OUT = [_]c.OperandDecl{
    .{ .name = "xq_out", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const Q2I8_QUANT_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "ascale_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "rsum_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_live", .spec = .scalar_u32, .required = true },
    .{ .name = "m_pad", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
};

const q2i8_quant_ld_f16 = makeLoaderNode("q2i8_quant_ld_f16", "Qmm2bQuantF16Loader", Q2I8_QUANT_HDR, VT_F16, &Q2I8_QUANT_IN_F16);
const q2i8_quant_ld_bf16 = makeLoaderNode("q2i8_quant_ld_bf16", "Qmm2bQuantBf16Loader", Q2I8_QUANT_HDR, VT_BF16, &Q2I8_QUANT_IN_BF16);
const q2i8_quant_st = makeStoreNode("q2i8_quant_st", "Qmm2bQuantStore", Q2I8_QUANT_HDR, VT_I8, &Q2I8_QUANT_OUT);

const q2i8_rotq_ld_f16 = makeLoaderNode("q2i8_rotq_ld_f16", "Qmm2bRotqF16Loader", Q2I8_ROTQ_HDR, VT_F16, &Q2I8_ROTQ_IN_F16);
const q2i8_rotq_ld_bf16 = makeLoaderNode("q2i8_rotq_ld_bf16", "Qmm2bRotqBf16Loader", Q2I8_ROTQ_HDR, VT_BF16, &Q2I8_ROTQ_IN_BF16);

pub const graph_qmm_2b_int8_quant_f16 = makeMapGraph("qmm_2b_int8_quant_f16", "Qmm2bInt8QuantCore", Q2I8_QUANT_HDR, VT_F16, VT_I8, &Q2I8_QUANT_CORE_OPS, 0, &q2i8_quant_ld_f16, &q2i8_quant_st);
pub const graph_qmm_2b_int8_quant_bf16 = makeMapGraph("qmm_2b_int8_quant_bf16", "Qmm2bInt8QuantCore", Q2I8_QUANT_HDR, VT_BF16, VT_I8, &Q2I8_QUANT_CORE_OPS, 0, &q2i8_quant_ld_bf16, &q2i8_quant_st);
pub const graph_qmm_2b_int8_rotq_f16 = makeMapGraph("qmm_2b_int8_rotq_f16", "Qmm2bInt8RotqCore", Q2I8_ROTQ_HDR, VT_F16, VT_I8, &Q2I8_QUANT_CORE_OPS, Q2I8_ROTQ_SMEM_BYTES, &q2i8_rotq_ld_f16, &q2i8_quant_st);
pub const graph_qmm_2b_int8_rotq_bf16 = makeMapGraph("qmm_2b_int8_rotq_bf16", "Qmm2bInt8RotqCore", Q2I8_ROTQ_HDR, VT_BF16, VT_I8, &Q2I8_QUANT_CORE_OPS, Q2I8_ROTQ_SMEM_BYTES, &q2i8_rotq_ld_bf16, &q2i8_quant_st);

pub const Qmm2bQuantParams = params.HostParamsType(graph_qmm_2b_int8_quant_f16.single);

fn q2i8GemmInOps(comptime st_vt: c.ValueType) [6]c.OperandDecl {
    return .{
        .{ .name = "xq_in", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "scales_t", .spec = .{ .buffer_ro = .{ .value_type = st_vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "biases_t", .spec = .{ .buffer_ro = .{ .value_type = st_vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "ascale_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        .{ .name = "rsum_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    };
}
const Q2I8_GEMM_IN_F16 = q2i8GemmInOps(VT_F16);
const Q2I8_GEMM_IN_BF16 = q2i8GemmInOps(VT_BF16);
const Q2I8_GEMM_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "m_pad", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "full_n", .spec = .scalar_u32, .required = true },
};

const q2i8_gemm_ld_f16_gen = makeLoaderNode("q2i8_gemm_ld_f16_gen", "Qmm2bGemmStF16GenLoader", Q2I8_GEMM_HDR, VT_I8, &Q2I8_GEMM_IN_F16);
const q2i8_gemm_ld_f16_neg = makeLoaderNode("q2i8_gemm_ld_f16_neg", "Qmm2bGemmStF16NegLoader", Q2I8_GEMM_HDR, VT_I8, &Q2I8_GEMM_IN_F16);
const q2i8_gemm_ld_bf16_gen = makeLoaderNode("q2i8_gemm_ld_bf16_gen", "Qmm2bGemmStBf16GenLoader", Q2I8_GEMM_HDR, VT_I8, &Q2I8_GEMM_IN_BF16);
const q2i8_gemm_ld_bf16_neg = makeLoaderNode("q2i8_gemm_ld_bf16_neg", "Qmm2bGemmStBf16NegLoader", Q2I8_GEMM_HDR, VT_I8, &Q2I8_GEMM_IN_BF16);
const q2i8_gemm_st_f16 = makeStoreNode("q2i8_gemm_st_f16", "Qmm2bGemmStoreF16", Q2I8_GEMM_HDR, VT_F16, &VQMM_OUT_F16);
const q2i8_gemm_st_bf16 = makeStoreNode("q2i8_gemm_st_bf16", "Qmm2bGemmStoreBf16", Q2I8_GEMM_HDR, VT_BF16, &VQMM_OUT_BF16);

pub const graph_qmm_2b_int8_gemm_stf16_gen_f16 = makeMapGraph("qmm_2b_int8_gemm_stf16_gen_f16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_F16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_f16_gen, &q2i8_gemm_st_f16);
pub const graph_qmm_2b_int8_gemm_stf16_neg_f16 = makeMapGraph("qmm_2b_int8_gemm_stf16_neg_f16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_F16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_f16_neg, &q2i8_gemm_st_f16);
pub const graph_qmm_2b_int8_gemm_stf16_gen_bf16 = makeMapGraph("qmm_2b_int8_gemm_stf16_gen_bf16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_BF16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_f16_gen, &q2i8_gemm_st_bf16);
pub const graph_qmm_2b_int8_gemm_stf16_neg_bf16 = makeMapGraph("qmm_2b_int8_gemm_stf16_neg_bf16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_BF16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_f16_neg, &q2i8_gemm_st_bf16);
pub const graph_qmm_2b_int8_gemm_stbf16_gen_f16 = makeMapGraph("qmm_2b_int8_gemm_stbf16_gen_f16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_F16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_bf16_gen, &q2i8_gemm_st_f16);
pub const graph_qmm_2b_int8_gemm_stbf16_neg_f16 = makeMapGraph("qmm_2b_int8_gemm_stbf16_neg_f16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_F16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_bf16_neg, &q2i8_gemm_st_f16);
pub const graph_qmm_2b_int8_gemm_stbf16_gen_bf16 = makeMapGraph("qmm_2b_int8_gemm_stbf16_gen_bf16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_BF16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_bf16_gen, &q2i8_gemm_st_bf16);
pub const graph_qmm_2b_int8_gemm_stbf16_neg_bf16 = makeMapGraph("qmm_2b_int8_gemm_stbf16_neg_bf16", "Qmm2bInt8GemmCore", Q2I8_GEMM_HDR, VT_I8, VT_BF16, &Q2I8_GEMM_CORE_OPS, 0, &q2i8_gemm_ld_bf16_neg, &q2i8_gemm_st_bf16);

pub const Qmm2bGemmParams = params.HostParamsType(graph_qmm_2b_int8_gemm_stf16_gen_f16.single);

// ── 4. LaneQmmNarrowCore (24 graphs) & LaneQmmCoopCore (12 graphs) ──────────

const LANE_NARROW_HDR = "qmm_nax/lane_qmm_narrow_core.qkh.hpp";
const LANE_COOP_HDR = "qmm_nax/lane_qmm_coop_core.qkh.hpp";
const LANE_PREFILL_HDR = "qmm_nax/lane_qmm_tiled_prefill_core.qkh.hpp";
const LANE_I8_QUANT_HDR = "qmm_nax/lane_qmm_int8_quant_core.qkh.hpp";
const LANE_I8_PREFILL_HDR = "qmm_nax/lane_qmm_int8_prefill_core.qkh.hpp";

pub const LANE_NARROW_SMEM_DIRECT: u32 = 7 * 2 * 8 * 32 * 4; // 14,336 B
pub const LANE_NARROW_SMEM_WIDEN: u32 = 8 * 32 * 16 * 4;     // 16,384 B
pub const LANE_COOP_SMEM_SK4: u32 = 3 * 16 * 64 * 4;         // 12,288 B
pub const LANE_COOP_SMEM_SK8: u32 = 7 * 16 * 64 * 4;         // 28,672 B
pub const LANE_PREFILL_SMEM: u32 = 64 * 72 * 2;              // 9,216 B
pub const LANE_I8_PREFILL_SMEM: u32 = 2 * 64 * 80 + 2 * 64 * 2 + 2 * 64 * 2; // 10,752 B

const LANE_PLAIN_IN = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "sb_t", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const LANE_TILED_IN = [_]c.OperandDecl{
    .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "st_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "bt_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const LANE_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "sk", .spec = .scalar_u32, .required = true },
    .{ .name = "sk_shift", .spec = .scalar_u32, .required = true },
    .{ .name = "n_tot", .spec = .scalar_u32, .required = true },
    .{ .name = "r0", .spec = .scalar_u32, .required = true },
};
const lane_st_bf16 = makeStoreNode("lane_st_bf16", "LaneQmmStoreBf16", LANE_NARROW_HDR, VT_BF16, &VQMM_OUT_BF16);

fn makeLaneNarrowGraph(comptime id: []const u8, comptime sym: []const u8, comptime tiled: bool, comptime widen: bool) tree.Graph {
    const ld = comptime makeLoaderNode(id ++ "_ld", sym, LANE_NARROW_HDR, VT_BF16, if (tiled) &LANE_TILED_IN else &LANE_PLAIN_IN);
    return makeMapGraph(id, "LaneQmmNarrowCore", LANE_NARROW_HDR, VT_BF16, VT_BF16, &LANE_CORE_OPS, if (widen) LANE_NARROW_SMEM_WIDEN else LANE_NARROW_SMEM_DIRECT, &ld, &lane_st_bf16);
}

pub const graph_lane_narrow_plain_b4_g32_t1 = makeLaneNarrowGraph("lane_narrow_plain_b4_g32_t1", "LaneNarrowPlainB4G32T1", false, false);
pub const graph_lane_narrow_plain_b4_g32_t2 = makeLaneNarrowGraph("lane_narrow_plain_b4_g32_t2", "LaneNarrowPlainB4G32T2", false, false);
pub const graph_lane_narrow_plain_b4_g64_t1 = makeLaneNarrowGraph("lane_narrow_plain_b4_g64_t1", "LaneNarrowPlainB4G64T1", false, false);
pub const graph_lane_narrow_plain_b4_g64_t2 = makeLaneNarrowGraph("lane_narrow_plain_b4_g64_t2", "LaneNarrowPlainB4G64T2", false, false);
pub const graph_lane_narrow_plain_b5_g32_t1 = makeLaneNarrowGraph("lane_narrow_plain_b5_g32_t1", "LaneNarrowPlainB5G32T1", false, true);
pub const graph_lane_narrow_plain_b5_g32_t2 = makeLaneNarrowGraph("lane_narrow_plain_b5_g32_t2", "LaneNarrowPlainB5G32T2", false, true);
pub const graph_lane_narrow_plain_b5_g64_t1 = makeLaneNarrowGraph("lane_narrow_plain_b5_g64_t1", "LaneNarrowPlainB5G64T1", false, true);
pub const graph_lane_narrow_plain_b5_g64_t2 = makeLaneNarrowGraph("lane_narrow_plain_b5_g64_t2", "LaneNarrowPlainB5G64T2", false, true);
pub const graph_lane_narrow_plain_b6_g32_t1 = makeLaneNarrowGraph("lane_narrow_plain_b6_g32_t1", "LaneNarrowPlainB6G32T1", false, true);
pub const graph_lane_narrow_plain_b6_g32_t2 = makeLaneNarrowGraph("lane_narrow_plain_b6_g32_t2", "LaneNarrowPlainB6G32T2", false, true);
pub const graph_lane_narrow_plain_b6_g64_t1 = makeLaneNarrowGraph("lane_narrow_plain_b6_g64_t1", "LaneNarrowPlainB6G64T1", false, true);
pub const graph_lane_narrow_plain_b6_g64_t2 = makeLaneNarrowGraph("lane_narrow_plain_b6_g64_t2", "LaneNarrowPlainB6G64T2", false, true);
pub const graph_lane_narrow_plain_b8_g32_t1 = makeLaneNarrowGraph("lane_narrow_plain_b8_g32_t1", "LaneNarrowPlainB8G32T1", false, false);
pub const graph_lane_narrow_plain_b8_g32_t2 = makeLaneNarrowGraph("lane_narrow_plain_b8_g32_t2", "LaneNarrowPlainB8G32T2", false, false);
pub const graph_lane_narrow_plain_b8_g64_t1 = makeLaneNarrowGraph("lane_narrow_plain_b8_g64_t1", "LaneNarrowPlainB8G64T1", false, false);
pub const graph_lane_narrow_plain_b8_g64_t2 = makeLaneNarrowGraph("lane_narrow_plain_b8_g64_t2", "LaneNarrowPlainB8G64T2", false, false);
pub const graph_lane_narrow_tiled_b4_g64_t1 = makeLaneNarrowGraph("lane_narrow_tiled_b4_g64_t1", "LaneNarrowTiledB4G64T1", true, false);
pub const graph_lane_narrow_tiled_b4_g64_t2 = makeLaneNarrowGraph("lane_narrow_tiled_b4_g64_t2", "LaneNarrowTiledB4G64T2", true, false);
pub const graph_lane_narrow_tiled_b5_g64_t1 = makeLaneNarrowGraph("lane_narrow_tiled_b5_g64_t1", "LaneNarrowTiledB5G64T1", true, true);
pub const graph_lane_narrow_tiled_b5_g64_t2 = makeLaneNarrowGraph("lane_narrow_tiled_b5_g64_t2", "LaneNarrowTiledB5G64T2", true, true);
pub const graph_lane_narrow_tiled_b6_g64_t1 = makeLaneNarrowGraph("lane_narrow_tiled_b6_g64_t1", "LaneNarrowTiledB6G64T1", true, true);
pub const graph_lane_narrow_tiled_b6_g64_t2 = makeLaneNarrowGraph("lane_narrow_tiled_b6_g64_t2", "LaneNarrowTiledB6G64T2", true, true);
pub const graph_lane_narrow_tiled_b8_g64_t1 = makeLaneNarrowGraph("lane_narrow_tiled_b8_g64_t1", "LaneNarrowTiledB8G64T1", true, false);
pub const graph_lane_narrow_tiled_b8_g64_t2 = makeLaneNarrowGraph("lane_narrow_tiled_b8_g64_t2", "LaneNarrowTiledB8G64T2", true, false);

pub const LaneQmmParams = params.HostParamsType(graph_lane_narrow_plain_b4_g32_t1.single);

fn makeLaneCoopGraph(comptime id: []const u8, comptime sym: []const u8, comptime tiled: bool, comptime smem_bytes: u32) tree.Graph {
    const ld = comptime makeLoaderNode(id ++ "_ld", sym, LANE_COOP_HDR, VT_BF16, if (tiled) &LANE_TILED_IN else &LANE_PLAIN_IN);
    return makeMapGraph(id, "LaneQmmCoopCore", LANE_COOP_HDR, VT_BF16, VT_BF16, &LANE_CORE_OPS, smem_bytes, &ld, &lane_st_bf16);
}

pub const graph_lane_coop_plain_g32_t1_sk4 = makeLaneCoopGraph("lane_coop_plain_g32_t1_sk4", "LaneCoopPlainG32T1Sk4", false, LANE_COOP_SMEM_SK4);
pub const graph_lane_coop_plain_g32_t2_sk4 = makeLaneCoopGraph("lane_coop_plain_g32_t2_sk4", "LaneCoopPlainG32T2Sk4", false, LANE_COOP_SMEM_SK4);
pub const graph_lane_coop_plain_g64_t1_sk4 = makeLaneCoopGraph("lane_coop_plain_g64_t1_sk4", "LaneCoopPlainG64T1Sk4", false, LANE_COOP_SMEM_SK4);
pub const graph_lane_coop_plain_g64_t2_sk4 = makeLaneCoopGraph("lane_coop_plain_g64_t2_sk4", "LaneCoopPlainG64T2Sk4", false, LANE_COOP_SMEM_SK4);
pub const graph_lane_coop_plain_g32_t1_sk8 = makeLaneCoopGraph("lane_coop_plain_g32_t1_sk8", "LaneCoopPlainG32T1Sk8", false, LANE_COOP_SMEM_SK8);
pub const graph_lane_coop_plain_g32_t2_sk8 = makeLaneCoopGraph("lane_coop_plain_g32_t2_sk8", "LaneCoopPlainG32T2Sk8", false, LANE_COOP_SMEM_SK8);
pub const graph_lane_coop_plain_g64_t1_sk8 = makeLaneCoopGraph("lane_coop_plain_g64_t1_sk8", "LaneCoopPlainG64T1Sk8", false, LANE_COOP_SMEM_SK8);
pub const graph_lane_coop_plain_g64_t2_sk8 = makeLaneCoopGraph("lane_coop_plain_g64_t2_sk8", "LaneCoopPlainG64T2Sk8", false, LANE_COOP_SMEM_SK8);
pub const graph_lane_coop_tiled_g64_t1_sk4 = makeLaneCoopGraph("lane_coop_tiled_g64_t1_sk4", "LaneCoopTiledG64T1Sk4", true, LANE_COOP_SMEM_SK4);
pub const graph_lane_coop_tiled_g64_t2_sk4 = makeLaneCoopGraph("lane_coop_tiled_g64_t2_sk4", "LaneCoopTiledG64T2Sk4", true, LANE_COOP_SMEM_SK4);
pub const graph_lane_coop_tiled_g64_t1_sk8 = makeLaneCoopGraph("lane_coop_tiled_g64_t1_sk8", "LaneCoopTiledG64T1Sk8", true, LANE_COOP_SMEM_SK8);
pub const graph_lane_coop_tiled_g64_t2_sk8 = makeLaneCoopGraph("lane_coop_tiled_g64_t2_sk8", "LaneCoopTiledG64T2Sk8", true, LANE_COOP_SMEM_SK8);

// ── 5. LaneQmmTiledPrefillCore (8 graphs) ───────────────────────────────────

const LANE_PREFILL_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "m_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "n_tot", .spec = .scalar_u32, .required = true },
    .{ .name = "r0", .spec = .scalar_u32, .required = true },
    .{ .name = "nt_shift", .spec = .scalar_u32, .required = true },
};

fn makeLanePrefillGraph(comptime id: []const u8, comptime sym: []const u8) tree.Graph {
    const ld = comptime makeLoaderNode(id ++ "_ld", sym, LANE_PREFILL_HDR, VT_BF16, &LANE_TILED_IN);
    return makeMapGraph(id, "LaneQmmTiledPrefillCore", LANE_PREFILL_HDR, VT_BF16, VT_BF16, &LANE_PREFILL_CORE_OPS, LANE_PREFILL_SMEM, &ld, &lane_st_bf16);
}

pub const graph_lane_prefill_b4_bm32 = makeLanePrefillGraph("lane_prefill_b4_bm32", "LanePrefillB4Bm32");
pub const graph_lane_prefill_b4_bm64 = makeLanePrefillGraph("lane_prefill_b4_bm64", "LanePrefillB4Bm64");
pub const graph_lane_prefill_b5_bm32 = makeLanePrefillGraph("lane_prefill_b5_bm32", "LanePrefillB5Bm32");
pub const graph_lane_prefill_b5_bm64 = makeLanePrefillGraph("lane_prefill_b5_bm64", "LanePrefillB5Bm64");
pub const graph_lane_prefill_b6_bm32 = makeLanePrefillGraph("lane_prefill_b6_bm32", "LanePrefillB6Bm32");
pub const graph_lane_prefill_b6_bm64 = makeLanePrefillGraph("lane_prefill_b6_bm64", "LanePrefillB6Bm64");
pub const graph_lane_prefill_b8_bm32 = makeLanePrefillGraph("lane_prefill_b8_bm32", "LanePrefillB8Bm32");
pub const graph_lane_prefill_b8_bm64 = makeLanePrefillGraph("lane_prefill_b8_bm64", "LanePrefillB8Bm64");

pub const LanePrefillParams = params.HostParamsType(graph_lane_prefill_b4_bm32.single);

// ── 6. LaneQmmInt8QuantCore (2 graphs) & LaneQmmInt8PrefillCore (3 graphs) ──

const LANE_I8_QUANT_OUT = [_]c.OperandDecl{
    .{ .name = "xq_out", .spec = .{ .buffer_wo = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const LANE_I8_QUANT_CORE_OPS = [_]c.OperandDecl{
    .{ .name = "xs_out", .spec = .{ .buffer_wo = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "m_live", .spec = .scalar_u32, .required = true },
    .{ .name = "m_pad", .spec = .scalar_u32, .required = true },
    .{ .name = "k_dim", .spec = .scalar_u32, .required = true },
    .{ .name = "tg_x", .spec = .scalar_u32, .required = true },
};
const lane_i8_q_ld_b4 = makeLoaderNode("lane_i8_q_ld_b4", "LaneInt8QuantB4Loader", LANE_I8_QUANT_HDR, VT_BF16, &Q2I8_QUANT_IN_BF16);
const lane_i8_q_ld_b68 = makeLoaderNode("lane_i8_q_ld_b68", "LaneInt8QuantB68Loader", LANE_I8_QUANT_HDR, VT_BF16, &Q2I8_QUANT_IN_BF16);
const lane_i8_q_st = makeStoreNode("lane_i8_q_st", "LaneInt8QuantStore", LANE_I8_QUANT_HDR, VT_I8, &LANE_I8_QUANT_OUT);

pub const graph_lane_int8_quant_b4 = makeMapGraph("lane_int8_quant_b4", "LaneQmmInt8QuantCore", LANE_I8_QUANT_HDR, VT_BF16, VT_I8, &LANE_I8_QUANT_CORE_OPS, 0, &lane_i8_q_ld_b4, &lane_i8_q_st);
pub const graph_lane_int8_quant_b68 = makeMapGraph("lane_int8_quant_b68", "LaneQmmInt8QuantCore", LANE_I8_QUANT_HDR, VT_BF16, VT_I8, &LANE_I8_QUANT_CORE_OPS, 0, &lane_i8_q_ld_b68, &lane_i8_q_st);

pub const LaneInt8QuantParams = params.HostParamsType(graph_lane_int8_quant_b4.single);

const LANE_I8_PREFILL_IN = [_]c.OperandDecl{
    .{ .name = "xq_in", .spec = .{ .buffer_ro = .{ .value_type = VT_I8, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "xs_in", .spec = .{ .buffer_ro = .{ .value_type = VT_F32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "w_q", .spec = .{ .buffer_ro = .{ .value_type = VT_U32, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "st_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
    .{ .name = "bt_in", .spec = .{ .buffer_ro = .{ .value_type = VT_BF16, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
};
const lane_i8_p_ld_b4 = makeLoaderNode("lane_i8_p_ld_b4", "LaneInt8PrefillB4", LANE_I8_PREFILL_HDR, VT_I8, &LANE_I8_PREFILL_IN);
const lane_i8_p_ld_b6 = makeLoaderNode("lane_i8_p_ld_b6", "LaneInt8PrefillB6", LANE_I8_PREFILL_HDR, VT_I8, &LANE_I8_PREFILL_IN);
const lane_i8_p_ld_b8 = makeLoaderNode("lane_i8_p_ld_b8", "LaneInt8PrefillB8", LANE_I8_PREFILL_HDR, VT_I8, &LANE_I8_PREFILL_IN);

pub const graph_lane_int8_prefill_b4 = makeMapGraph("lane_int8_prefill_b4", "LaneQmmInt8PrefillCore", LANE_I8_PREFILL_HDR, VT_I8, VT_BF16, &LANE_PREFILL_CORE_OPS, LANE_I8_PREFILL_SMEM, &lane_i8_p_ld_b4, &lane_st_bf16);
pub const graph_lane_int8_prefill_b6 = makeMapGraph("lane_int8_prefill_b6", "LaneQmmInt8PrefillCore", LANE_I8_PREFILL_HDR, VT_I8, VT_BF16, &LANE_PREFILL_CORE_OPS, LANE_I8_PREFILL_SMEM, &lane_i8_p_ld_b6, &lane_st_bf16);
pub const graph_lane_int8_prefill_b8 = makeMapGraph("lane_int8_prefill_b8", "LaneQmmInt8PrefillCore", LANE_I8_PREFILL_HDR, VT_I8, VT_BF16, &LANE_PREFILL_CORE_OPS, LANE_I8_PREFILL_SMEM, &lane_i8_p_ld_b8, &lane_st_bf16);

// ── Graph registry for turbonax-fusion-gen (72 graphs) ──────────────────────

pub const GraphEntry = struct {
    graph: tree.Graph,
    unserved_math_mode: ?[]const u8 = "mlx_safe",
};

pub const GRAPHS = [_]GraphEntry{
    // vqmm_nax (8)
    .{ .graph = graph_vqmm_nax_m16_b4_bf16 },
    .{ .graph = graph_vqmm_nax_m16_b5_bf16 },
    .{ .graph = graph_vqmm_nax_m16_b6_bf16 },
    .{ .graph = graph_vqmm_nax_m16_b8_bf16 },
    .{ .graph = graph_vqmm_nax_m16_b4_f16 },
    .{ .graph = graph_vqmm_nax_m16_b5_f16 },
    .{ .graph = graph_vqmm_nax_m16_b6_f16 },
    .{ .graph = graph_vqmm_nax_m16_b8_f16 },
    // qmv_nax2 (3)
    .{ .graph = graph_qmv_nax2_narrow_f16_hdq },
    .{ .graph = graph_qmv_nax2_narrow_f16_f32dq },
    .{ .graph = graph_qmv_nax2_narrow_bf16 },
    // qmm_2b_int8 (12)
    .{ .graph = graph_qmm_2b_int8_quant_f16 },
    .{ .graph = graph_qmm_2b_int8_quant_bf16 },
    .{ .graph = graph_qmm_2b_int8_rotq_f16 },
    .{ .graph = graph_qmm_2b_int8_rotq_bf16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stf16_gen_f16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stf16_neg_f16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stf16_gen_bf16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stf16_neg_bf16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stbf16_gen_f16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stbf16_neg_f16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stbf16_gen_bf16 },
    .{ .graph = graph_qmm_2b_int8_gemm_stbf16_neg_bf16 },
    // lane_qmm narrow (24)
    .{ .graph = graph_lane_narrow_plain_b4_g32_t1 },
    .{ .graph = graph_lane_narrow_plain_b4_g32_t2 },
    .{ .graph = graph_lane_narrow_plain_b4_g64_t1 },
    .{ .graph = graph_lane_narrow_plain_b4_g64_t2 },
    .{ .graph = graph_lane_narrow_plain_b5_g32_t1 },
    .{ .graph = graph_lane_narrow_plain_b5_g32_t2 },
    .{ .graph = graph_lane_narrow_plain_b5_g64_t1 },
    .{ .graph = graph_lane_narrow_plain_b5_g64_t2 },
    .{ .graph = graph_lane_narrow_plain_b6_g32_t1 },
    .{ .graph = graph_lane_narrow_plain_b6_g32_t2 },
    .{ .graph = graph_lane_narrow_plain_b6_g64_t1 },
    .{ .graph = graph_lane_narrow_plain_b6_g64_t2 },
    .{ .graph = graph_lane_narrow_plain_b8_g32_t1 },
    .{ .graph = graph_lane_narrow_plain_b8_g32_t2 },
    .{ .graph = graph_lane_narrow_plain_b8_g64_t1 },
    .{ .graph = graph_lane_narrow_plain_b8_g64_t2 },
    .{ .graph = graph_lane_narrow_tiled_b4_g64_t1 },
    .{ .graph = graph_lane_narrow_tiled_b4_g64_t2 },
    .{ .graph = graph_lane_narrow_tiled_b5_g64_t1 },
    .{ .graph = graph_lane_narrow_tiled_b5_g64_t2 },
    .{ .graph = graph_lane_narrow_tiled_b6_g64_t1 },
    .{ .graph = graph_lane_narrow_tiled_b6_g64_t2 },
    .{ .graph = graph_lane_narrow_tiled_b8_g64_t1 },
    .{ .graph = graph_lane_narrow_tiled_b8_g64_t2 },
    // lane_qmm coop (12)
    .{ .graph = graph_lane_coop_plain_g32_t1_sk4 },
    .{ .graph = graph_lane_coop_plain_g32_t2_sk4 },
    .{ .graph = graph_lane_coop_plain_g64_t1_sk4 },
    .{ .graph = graph_lane_coop_plain_g64_t2_sk4 },
    .{ .graph = graph_lane_coop_plain_g32_t1_sk8 },
    .{ .graph = graph_lane_coop_plain_g32_t2_sk8 },
    .{ .graph = graph_lane_coop_plain_g64_t1_sk8 },
    .{ .graph = graph_lane_coop_plain_g64_t2_sk8 },
    .{ .graph = graph_lane_coop_tiled_g64_t1_sk4 },
    .{ .graph = graph_lane_coop_tiled_g64_t2_sk4 },
    .{ .graph = graph_lane_coop_tiled_g64_t1_sk8 },
    .{ .graph = graph_lane_coop_tiled_g64_t2_sk8 },
    // lane_qmm tiled prefill (8)
    .{ .graph = graph_lane_prefill_b4_bm32 },
    .{ .graph = graph_lane_prefill_b4_bm64 },
    .{ .graph = graph_lane_prefill_b5_bm32 },
    .{ .graph = graph_lane_prefill_b5_bm64 },
    .{ .graph = graph_lane_prefill_b6_bm32 },
    .{ .graph = graph_lane_prefill_b6_bm64 },
    .{ .graph = graph_lane_prefill_b8_bm32 },
    .{ .graph = graph_lane_prefill_b8_bm64 },
    // lane_qmm int8 (5)
    .{ .graph = graph_lane_int8_quant_b4 },
    .{ .graph = graph_lane_int8_quant_b68 },
    .{ .graph = graph_lane_int8_prefill_b4 },
    .{ .graph = graph_lane_int8_prefill_b6 },
    .{ .graph = graph_lane_int8_prefill_b8 },
};

comptime {
    @setEvalBranchQuota(500_000);
    for (GRAPHS) |entry| {
        _ = tree.assertValidGraph(entry.graph, .fast_lossless, .metal);
    }
    if (@sizeOf(VqmmNaxM16Params) != 12) @compileError("VqmmNaxM16Params size mismatch");
    if (@sizeOf(QmvNax2Params) != 12) @compileError("QmvNax2Params size mismatch");
    if (@sizeOf(Qmm2bQuantParams) != 12) @compileError("Qmm2bQuantParams size mismatch");
    if (@sizeOf(Qmm2bGemmParams) != 16) @compileError("Qmm2bGemmParams size mismatch");
    if (@sizeOf(LaneQmmParams) != 28) @compileError("LaneQmmParams size mismatch");
    if (@sizeOf(LanePrefillParams) != 24) @compileError("LanePrefillParams size mismatch");
    if (@sizeOf(LaneInt8QuantParams) != 16) @compileError("LaneInt8QuantParams size mismatch");
}
