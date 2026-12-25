// SPDX-License-Identifier: Apache-2.0
//! Composable Hardware NAX W8A16 KGDAG graphs (`NaxW8A16Core`, `groups/nax_int8/`).
//!
//! Covers:
//!   - `hint8_w8a16_b256` pre-rotated single (`M = 1..32`, `BM in {16, 8}`, `(BN, KS) in {(64,2), (32,4), (32,2)}`),
//!     including served TSV row `L248` (`tnx_hint8_w8a16_b256_bn32_ks4`).
//!   - `hint8_w8a16_b256` pre-rotated `MULTI3` (`x0, x1, x2`, runtime `n_split0, n_split1`).
//!   - `hint8_w8a16_b256` single-launch inline `ROT_X` (`M = 1..8`, `MAX_M in {4, 8}`, `bf16`/`f16`/`f32` input).
//!   - `hint8_w8a16_hw` RF row-scale (`M = 1..16`, `ws [N]`, `(BN, KS) in {(64,2), (32,4)}`, single + `MULTI3`).

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;

pub const W8A16_B256_FG: u32 = 256;
pub const W8A16_B256_MAX_M: u32 = 32;
pub const W8A16_B256_ROT_MAX_M: u32 = 8;
pub const W8A16_HW_MIN_K: u32 = 64;
pub const W8A16_HW_MAX_M: u32 = 16;
pub const W8A16_MAX_K: u32 = 65536;

pub const W8A16Params = extern struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
};

pub const W8A16Multi3Params = extern struct {
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    n_split0: u32,
    n_split1: u32,
};

pub const GraphEntry = struct {
    graph: tree.Graph,
    served_base_name: ?[]const u8 = null,
    unserved_math_mode: ?[]const u8 = null,
};

pub fn redSmemBytes(comptime cb: u32, comptime ks: u32) u32 {
    return if (ks > 1) cb * (ks - 1) * 16 * 32 * 4 else 0;
}

pub fn rotSmemBytes(comptime cb: u32, comptime ks: u32, comptime max_m: u32) u32 {
    const nsg = cb * ks;
    const tx = nsg * max_m * 264 * 2;
    const tr = redSmemBytes(cb, ks);
    const m = if (tx > tr) tx else tr;
    return (m + 15) & ~@as(u32, 15);
}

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
const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = ALL_VT,
    .allowed_addr_spaces = ALL_ADDR,
    .allowed_index_domains = ALL_DOMAINS,
    .max_buffers = 8,
};

const RATIO_1_1: c.WidthRatio = .{ .in_width = 1, .out_width = 1 };
const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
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

const ROW_COL_CTX: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = true,
    .head_idx = false,
};

const TILES_W8A16 = [_]c.TileShape{.{ .m = 1, .n = 32, .k = 256 }};

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType) c.OperandDecl {
    return .{
        .name = name,
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .row } },
        .required = true,
    };
}

fn scalarU32(comptime name: []const u8) c.OperandDecl {
    return .{ .name = name, .spec = .scalar_u32, .required = true };
}

fn refStub(comptime tag: []const u8) tree.CpuRefFn {
    return struct {
        fn run(ctx: *tree.CpuRefContext) anyerror!void {
            try ctx.record(tag);
        }
    }.run;
}

const W8A16_MAP_SLOTS: tree.MapSlotContracts = .{
    .in = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_W8A16,
        .accepted_type_pairs = &.{
            .{ .in = VT_BF16, .out = VT_F32 },
            .{ .in = VT_F16, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
    .store = .{
        .accepted_granularity = .row_segment,
        .accepted_tiles = &TILES_W8A16,
        .accepted_type_pairs = &.{
            .{ .in = VT_F32, .out = VT_BF16 },
            .{ .in = VT_F32, .out = VT_F16 },
            .{ .in = VT_F32, .out = VT_F32 },
        },
        .accepted_width_ratio = RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CTX,
        .operand_constraints = ROOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    },
};

const SINGLE_OPS = [_]c.OperandDecl{
    roBuf("x_rot", VT_BF16),
    roBuf("wq", VT_I8),
    roBuf("ws", VT_F32),
};

const MULTI3_OPS = [_]c.OperandDecl{
    roBuf("x0", VT_BF16),
    roBuf("x1", VT_BF16),
    roBuf("x2", VT_BF16),
    roBuf("wq", VT_I8),
    roBuf("ws", VT_F32),
};

const ROT_BF16_OPS = [_]c.OperandDecl{ roBuf("x", VT_BF16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const ROT_F16_OPS = [_]c.OperandDecl{ roBuf("x", VT_F16), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };
const ROT_F32_OPS = [_]c.OperandDecl{ roBuf("x", VT_F32), roBuf("wq", VT_I8), roBuf("ws", VT_F32) };

const SINGLE_SCALARS = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("k_dim") };
const MULTI3_SCALARS = [_]c.OperandDecl{ scalarU32("m_rows"), scalarU32("n_cols"), scalarU32("k_dim"), scalarU32("n_split0"), scalarU32("n_split1") };

fn makeLoaderNode(
    comptime id: []const u8,
    comptime cpp_symbol: []const u8,
    comptime in_vt: c.ValueType,
    comptime operands: []const c.OperandDecl,
) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_W8A16,
            .type_pairs = &.{.{ .in = in_vt, .out = VT_F32 }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = operands,
            .needs_context = ROW_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_int8/nax_w8a16_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeStoreNode(comptime id: []const u8, comptime cpp_symbol: []const u8, comptime out_vt: c.ValueType) tree.KernelNode {
    return tree.KernelNode.init(
        id,
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .row_segment,
            .supported_tiles = &TILES_W8A16,
            .type_pairs = &.{.{ .in = VT_F32, .out = out_vt }},
            .width_ratio = RATIO_1_1,
            .output_transform = .none,
            .operands = &.{woBuf("y", out_vt)},
            .needs_context = ROW_COL_CTX,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 256,
            .cpp_symbol = cpp_symbol,
            .cpp_header = "nax_int8/nax_w8a16_core.qkh.hpp",
        },
        refStub(id),
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

pub const node_store_bf16 = makeStoreNode("nax_w8a16_bf16_store", "W8A16Bf16Store", VT_BF16);
pub const node_store_f16 = makeStoreNode("nax_w8a16_f16_store", "W8A16F16Store", VT_F16);
pub const node_store_f32 = makeStoreNode("nax_w8a16_f32_store", "W8A16F32Store", VT_F32);

// B256F pre-rotated single loaders
pub const node_b256_bm16_bn64_ks2 = makeLoaderNode("w8a16_b256_bm16_bn64_ks2_ldr", "W8A16B256Bm16Bn64Ks2Loader", VT_BF16, &SINGLE_OPS);
pub const node_b256_bm16_bn32_ks4 = makeLoaderNode("w8a16_b256_bm16_bn32_ks4_ldr", "W8A16B256Bm16Bn32Ks4Loader", VT_BF16, &SINGLE_OPS);
pub const node_b256_bm16_bn32_ks2 = makeLoaderNode("w8a16_b256_bm16_bn32_ks2_ldr", "W8A16B256Bm16Bn32Ks2Loader", VT_BF16, &SINGLE_OPS);
pub const node_b256_bm8_bn64_ks2 = makeLoaderNode("w8a16_b256_bm8_bn64_ks2_ldr", "W8A16B256Bm8Bn64Ks2Loader", VT_BF16, &SINGLE_OPS);
pub const node_b256_bm8_bn32_ks4 = makeLoaderNode("w8a16_b256_bm8_bn32_ks4_ldr", "W8A16B256Bm8Bn32Ks4Loader", VT_BF16, &SINGLE_OPS);
pub const node_b256_bm8_bn32_ks2 = makeLoaderNode("w8a16_b256_bm8_bn32_ks2_ldr", "W8A16B256Bm8Bn32Ks2Loader", VT_BF16, &SINGLE_OPS);

// B256F pre-rotated MULTI3 loaders
pub const node_b256_m3_bm16_bn64_ks2 = makeLoaderNode("w8a16_b256_m3_bm16_bn64_ks2_ldr", "W8A16B256M3Bm16Bn64Ks2Loader", VT_BF16, &MULTI3_OPS);
pub const node_b256_m3_bm16_bn32_ks4 = makeLoaderNode("w8a16_b256_m3_bm16_bn32_ks4_ldr", "W8A16B256M3Bm16Bn32Ks4Loader", VT_BF16, &MULTI3_OPS);
pub const node_b256_m3_bm16_bn32_ks2 = makeLoaderNode("w8a16_b256_m3_bm16_bn32_ks2_ldr", "W8A16B256M3Bm16Bn32Ks2Loader", VT_BF16, &MULTI3_OPS);
pub const node_b256_m3_bm8_bn64_ks2 = makeLoaderNode("w8a16_b256_m3_bm8_bn64_ks2_ldr", "W8A16B256M3Bm8Bn64Ks2Loader", VT_BF16, &MULTI3_OPS);
pub const node_b256_m3_bm8_bn32_ks4 = makeLoaderNode("w8a16_b256_m3_bm8_bn32_ks4_ldr", "W8A16B256M3Bm8Bn32Ks4Loader", VT_BF16, &MULTI3_OPS);
pub const node_b256_m3_bm8_bn32_ks2 = makeLoaderNode("w8a16_b256_m3_bm8_bn32_ks2_ldr", "W8A16B256M3Bm8Bn32Ks2Loader", VT_BF16, &MULTI3_OPS);

// B256F inline ROT_X loaders
pub const node_rot_bf16_m4_bm16_bn64_ks2 = makeLoaderNode("w8a16_rot_bf16_m4_bm16_bn64_ks2_ldr", "W8A16B256RotBf16M4Bm16Bn64Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m4_bm16_bn32_ks4 = makeLoaderNode("w8a16_rot_bf16_m4_bm16_bn32_ks4_ldr", "W8A16B256RotBf16M4Bm16Bn32Ks4Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m4_bm16_bn32_ks2 = makeLoaderNode("w8a16_rot_bf16_m4_bm16_bn32_ks2_ldr", "W8A16B256RotBf16M4Bm16Bn32Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m8_bm16_bn64_ks2 = makeLoaderNode("w8a16_rot_bf16_m8_bm16_bn64_ks2_ldr", "W8A16B256RotBf16M8Bm16Bn64Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m8_bm16_bn32_ks4 = makeLoaderNode("w8a16_rot_bf16_m8_bm16_bn32_ks4_ldr", "W8A16B256RotBf16M8Bm16Bn32Ks4Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m8_bm16_bn32_ks2 = makeLoaderNode("w8a16_rot_bf16_m8_bm16_bn32_ks2_ldr", "W8A16B256RotBf16M8Bm16Bn32Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m4_bm8_bn64_ks2 = makeLoaderNode("w8a16_rot_bf16_m4_bm8_bn64_ks2_ldr", "W8A16B256RotBf16M4Bm8Bn64Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m4_bm8_bn32_ks4 = makeLoaderNode("w8a16_rot_bf16_m4_bm8_bn32_ks4_ldr", "W8A16B256RotBf16M4Bm8Bn32Ks4Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m4_bm8_bn32_ks2 = makeLoaderNode("w8a16_rot_bf16_m4_bm8_bn32_ks2_ldr", "W8A16B256RotBf16M4Bm8Bn32Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m8_bm8_bn64_ks2 = makeLoaderNode("w8a16_rot_bf16_m8_bm8_bn64_ks2_ldr", "W8A16B256RotBf16M8Bm8Bn64Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m8_bm8_bn32_ks4 = makeLoaderNode("w8a16_rot_bf16_m8_bm8_bn32_ks4_ldr", "W8A16B256RotBf16M8Bm8Bn32Ks4Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_bf16_m8_bm8_bn32_ks2 = makeLoaderNode("w8a16_rot_bf16_m8_bm8_bn32_ks2_ldr", "W8A16B256RotBf16M8Bm8Bn32Ks2Loader", VT_BF16, &ROT_BF16_OPS);
pub const node_rot_f16_m8_bm16_bn64_ks2 = makeLoaderNode("w8a16_rot_f16_m8_bm16_bn64_ks2_ldr", "W8A16B256RotF16M8Bm16Bn64Ks2Loader", VT_F16, &ROT_F16_OPS);
pub const node_rot_f16_m8_bm16_bn32_ks4 = makeLoaderNode("w8a16_rot_f16_m8_bm16_bn32_ks4_ldr", "W8A16B256RotF16M8Bm16Bn32Ks4Loader", VT_F16, &ROT_F16_OPS);
pub const node_rot_f32_m8_bm16_bn64_ks2 = makeLoaderNode("w8a16_rot_f32_m8_bm16_bn64_ks2_ldr", "W8A16B256RotF32M8Bm16Bn64Ks2Loader", VT_F32, &ROT_F32_OPS);
pub const node_rot_f32_m8_bm16_bn32_ks4 = makeLoaderNode("w8a16_rot_f32_m8_bm16_bn32_ks4_ldr", "W8A16B256RotF32M8Bm16Bn32Ks4Loader", VT_F32, &ROT_F32_OPS);

// HW RF row-scale loaders
pub const node_hw_bn64_ks2 = makeLoaderNode("w8a16_hw_bn64_ks2_ldr", "W8A16HwBn64Ks2Loader", VT_BF16, &SINGLE_OPS);
pub const node_hw_bn32_ks4 = makeLoaderNode("w8a16_hw_bn32_ks4_ldr", "W8A16HwBn32Ks4Loader", VT_BF16, &SINGLE_OPS);
pub const node_hw_m3_bn64_ks2 = makeLoaderNode("w8a16_hw_m3_bn64_ks2_ldr", "W8A16HwM3Bn64Ks2Loader", VT_BF16, &MULTI3_OPS);
pub const node_hw_m3_bn32_ks4 = makeLoaderNode("w8a16_hw_m3_bn32_ks4_ldr", "W8A16HwM3Bn32Ks4Loader", VT_BF16, &MULTI3_OPS);

fn makeW8A16Graph(
    comptime id: []const u8,
    comptime smem_bytes: u32,
    comptime scalars: []const c.OperandDecl,
    comptime in_node: *const tree.KernelNode,
    comptime store_node: *const tree.KernelNode,
) tree.Graph {
    return .{
        .single = .{
            .map = tree.MapCore.initMinimalMetal(
                id,
                .{
                    .role = .core_map,
                    .in_arity = 1,
                    .out_arity = 1,
                    .granularity = .row_segment,
                    .supported_tiles = &TILES_W8A16,
                    .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
                    .width_ratio = RATIO_1_1,
                    .output_transform = .none,
                    .operands = scalars,
                    .needs_context = c.ContextMask.empty,
                    .load_schedule = .default,
                    .block_m = 1,
                    .block_k = 256,
                    .cpp_symbol = "NaxW8A16Core",
                    .cpp_header = "nax_int8/nax_w8a16_core.qkh.hpp",
                },
                ROOT_CONSTRAINTS,
                smem_bytes,
                refStub(id),
                METAL_ONLY_BACKEND,
                .{ .in = in_node, .store = store_node },
                W8A16_MAP_SLOTS,
            ),
        },
    };
}

// ── B256F pre-rotated single (15 graphs) ──
pub const graph_w8a16_b256_bm16_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn64_ks2_bf16", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_b256_bm16_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_b256_bm16_bn64_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn64_ks2_f16", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_b256_bm16_bn64_ks2, &node_store_f16);
pub const graph_w8a16_b256_bm16_bn64_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn64_ks2_f32", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_b256_bm16_bn64_ks2, &node_store_f32);
pub const graph_w8a16_b256_bm16_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn32_ks4_bf16", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_b256_bm16_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_b256_bm16_bn32_ks4_f16 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn32_ks4_f16", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_b256_bm16_bn32_ks4, &node_store_f16);
pub const graph_w8a16_b256_bm16_bn32_ks4_f32 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn32_ks4_f32", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_b256_bm16_bn32_ks4, &node_store_f32);
pub const graph_w8a16_b256_bm16_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn32_ks2_bf16", redSmemBytes(1, 2), &SINGLE_SCALARS, &node_b256_bm16_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_b256_bm16_bn32_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn32_ks2_f16", redSmemBytes(1, 2), &SINGLE_SCALARS, &node_b256_bm16_bn32_ks2, &node_store_f16);
pub const graph_w8a16_b256_bm16_bn32_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_b256_bm16_bn32_ks2_f32", redSmemBytes(1, 2), &SINGLE_SCALARS, &node_b256_bm16_bn32_ks2, &node_store_f32);
pub const graph_w8a16_b256_bm8_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_bm8_bn64_ks2_bf16", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_b256_bm8_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_b256_bm8_bn64_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_b256_bm8_bn64_ks2_f32", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_b256_bm8_bn64_ks2, &node_store_f32);
pub const graph_w8a16_b256_bm8_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_bm8_bn32_ks4_bf16", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_b256_bm8_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_b256_bm8_bn32_ks4_f32 = makeW8A16Graph("nax_int8_w8a16_b256_bm8_bn32_ks4_f32", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_b256_bm8_bn32_ks4, &node_store_f32);
pub const graph_w8a16_b256_bm8_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_bm8_bn32_ks2_bf16", redSmemBytes(1, 2), &SINGLE_SCALARS, &node_b256_bm8_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_b256_bm8_bn32_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_b256_bm8_bn32_ks2_f32", redSmemBytes(1, 2), &SINGLE_SCALARS, &node_b256_bm8_bn32_ks2, &node_store_f32);

// ── B256F pre-rotated MULTI3 (12 graphs) ──
pub const graph_w8a16_b256_m3_bm16_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn64_ks2_bf16", redSmemBytes(2, 2), &MULTI3_SCALARS, &node_b256_m3_bm16_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_b256_m3_bm16_bn64_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn64_ks2_f16", redSmemBytes(2, 2), &MULTI3_SCALARS, &node_b256_m3_bm16_bn64_ks2, &node_store_f16);
pub const graph_w8a16_b256_m3_bm16_bn64_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn64_ks2_f32", redSmemBytes(2, 2), &MULTI3_SCALARS, &node_b256_m3_bm16_bn64_ks2, &node_store_f32);
pub const graph_w8a16_b256_m3_bm16_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn32_ks4_bf16", redSmemBytes(1, 4), &MULTI3_SCALARS, &node_b256_m3_bm16_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_b256_m3_bm16_bn32_ks4_f16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn32_ks4_f16", redSmemBytes(1, 4), &MULTI3_SCALARS, &node_b256_m3_bm16_bn32_ks4, &node_store_f16);
pub const graph_w8a16_b256_m3_bm16_bn32_ks4_f32 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn32_ks4_f32", redSmemBytes(1, 4), &MULTI3_SCALARS, &node_b256_m3_bm16_bn32_ks4, &node_store_f32);
pub const graph_w8a16_b256_m3_bm16_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn32_ks2_bf16", redSmemBytes(1, 2), &MULTI3_SCALARS, &node_b256_m3_bm16_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_b256_m3_bm16_bn32_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn32_ks2_f16", redSmemBytes(1, 2), &MULTI3_SCALARS, &node_b256_m3_bm16_bn32_ks2, &node_store_f16);
pub const graph_w8a16_b256_m3_bm16_bn32_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm16_bn32_ks2_f32", redSmemBytes(1, 2), &MULTI3_SCALARS, &node_b256_m3_bm16_bn32_ks2, &node_store_f32);
pub const graph_w8a16_b256_m3_bm8_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm8_bn64_ks2_bf16", redSmemBytes(2, 2), &MULTI3_SCALARS, &node_b256_m3_bm8_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_b256_m3_bm8_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm8_bn32_ks4_bf16", redSmemBytes(1, 4), &MULTI3_SCALARS, &node_b256_m3_bm8_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_b256_m3_bm8_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_b256_m3_bm8_bn32_ks2_bf16", redSmemBytes(1, 2), &MULTI3_SCALARS, &node_b256_m3_bm8_bn32_ks2, &node_store_bf16);

// ── B256F inline ROT_X (24 graphs) ──
pub const graph_w8a16_rot_bf16_m4_bm16_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m4_bm16_bn64_ks2_bf16", rotSmemBytes(2, 2, 4), &SINGLE_SCALARS, &node_rot_bf16_m4_bm16_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16", rotSmemBytes(1, 4, 4), &SINGLE_SCALARS, &node_rot_bf16_m4_bm16_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m4_bm16_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m4_bm16_bn32_ks2_bf16", rotSmemBytes(1, 2, 4), &SINGLE_SCALARS, &node_rot_bf16_m4_bm16_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_bf16", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_bf16", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm16_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks2_bf16", rotSmemBytes(1, 2, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_f16", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn64_ks2, &node_store_f16);
pub const graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn64_ks2_f32", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn64_ks2, &node_store_f32);
pub const graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_f16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_f16", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn32_ks4, &node_store_f16);
pub const graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_f32 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm16_bn32_ks4_f32", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm16_bn32_ks4, &node_store_f32);
pub const graph_w8a16_rot_bf16_m4_bm8_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m4_bm8_bn64_ks2_bf16", rotSmemBytes(2, 2, 4), &SINGLE_SCALARS, &node_rot_bf16_m4_bm8_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m4_bm8_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m4_bm8_bn32_ks4_bf16", rotSmemBytes(1, 4, 4), &SINGLE_SCALARS, &node_rot_bf16_m4_bm8_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m4_bm8_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m4_bm8_bn32_ks2_bf16", rotSmemBytes(1, 2, 4), &SINGLE_SCALARS, &node_rot_bf16_m4_bm8_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm8_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm8_bn64_ks2_bf16", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm8_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm8_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm8_bn32_ks4_bf16", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm8_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_rot_bf16_m8_bm8_bn32_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_bf16_m8_bm8_bn32_ks2_bf16", rotSmemBytes(1, 2, 8), &SINGLE_SCALARS, &node_rot_bf16_m8_bm8_bn32_ks2, &node_store_bf16);
pub const graph_w8a16_rot_f16_m8_bm16_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_f16_m8_bm16_bn64_ks2_bf16", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_f16_m8_bm16_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_rot_f16_m8_bm16_bn64_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_rot_f16_m8_bm16_bn64_ks2_f16", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_f16_m8_bm16_bn64_ks2, &node_store_f16);
pub const graph_w8a16_rot_f16_m8_bm16_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_f16_m8_bm16_bn32_ks4_bf16", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_f16_m8_bm16_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_rot_f16_m8_bm16_bn32_ks4_f16 = makeW8A16Graph("nax_int8_w8a16_rot_f16_m8_bm16_bn32_ks4_f16", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_f16_m8_bm16_bn32_ks4, &node_store_f16);
pub const graph_w8a16_rot_f32_m8_bm16_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_f32_m8_bm16_bn64_ks2_bf16", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_f32_m8_bm16_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_rot_f32_m8_bm16_bn64_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_rot_f32_m8_bm16_bn64_ks2_f32", rotSmemBytes(2, 2, 8), &SINGLE_SCALARS, &node_rot_f32_m8_bm16_bn64_ks2, &node_store_f32);
pub const graph_w8a16_rot_f32_m8_bm16_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_rot_f32_m8_bm16_bn32_ks4_bf16", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_f32_m8_bm16_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_rot_f32_m8_bm16_bn32_ks4_f32 = makeW8A16Graph("nax_int8_w8a16_rot_f32_m8_bm16_bn32_ks4_f32", rotSmemBytes(1, 4, 8), &SINGLE_SCALARS, &node_rot_f32_m8_bm16_bn32_ks4, &node_store_f32);

// ── HW RF row-scale (8 graphs) ──
pub const graph_w8a16_hw_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_hw_bn64_ks2_bf16", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_hw_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_hw_bn64_ks2_f16 = makeW8A16Graph("nax_int8_w8a16_hw_bn64_ks2_f16", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_hw_bn64_ks2, &node_store_f16);
pub const graph_w8a16_hw_bn64_ks2_f32 = makeW8A16Graph("nax_int8_w8a16_hw_bn64_ks2_f32", redSmemBytes(2, 2), &SINGLE_SCALARS, &node_hw_bn64_ks2, &node_store_f32);
pub const graph_w8a16_hw_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_hw_bn32_ks4_bf16", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_hw_bn32_ks4, &node_store_bf16);
pub const graph_w8a16_hw_bn32_ks4_f16 = makeW8A16Graph("nax_int8_w8a16_hw_bn32_ks4_f16", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_hw_bn32_ks4, &node_store_f16);
pub const graph_w8a16_hw_bn32_ks4_f32 = makeW8A16Graph("nax_int8_w8a16_hw_bn32_ks4_f32", redSmemBytes(1, 4), &SINGLE_SCALARS, &node_hw_bn32_ks4, &node_store_f32);
pub const graph_w8a16_hw_m3_bn64_ks2_bf16 = makeW8A16Graph("nax_int8_w8a16_hw_m3_bn64_ks2_bf16", redSmemBytes(2, 2), &MULTI3_SCALARS, &node_hw_m3_bn64_ks2, &node_store_bf16);
pub const graph_w8a16_hw_m3_bn32_ks4_bf16 = makeW8A16Graph("nax_int8_w8a16_hw_m3_bn32_ks4_bf16", redSmemBytes(1, 4), &MULTI3_SCALARS, &node_hw_m3_bn32_ks4, &node_store_bf16);

pub const GRAPHS = [_]GraphEntry{
    // B256F pre-rotated single
    .{ .graph = graph_w8a16_b256_bm16_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm16_bn64_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm16_bn64_ks2_f32, .unserved_math_mode = "mlx_safe" },
    // Served TSV row L248 (`tnx_hint8_w8a16_b256_bn32_ks4`, `.mlx_safe`)
    .{ .graph = graph_w8a16_b256_bm16_bn32_ks4_bf16, .served_base_name = "tnx_hint8_w8a16_b256_bn32_ks4" },
    .{ .graph = graph_w8a16_b256_bm16_bn32_ks4_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm16_bn32_ks4_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm16_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm16_bn32_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm16_bn32_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm8_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm8_bn64_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm8_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm8_bn32_ks4_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm8_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_bm8_bn32_ks2_f32, .unserved_math_mode = "mlx_safe" },
    // B256F pre-rotated MULTI3
    .{ .graph = graph_w8a16_b256_m3_bm16_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn64_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn64_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn32_ks4_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn32_ks4_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn32_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm16_bn32_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm8_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm8_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_b256_m3_bm8_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    // B256F inline ROT_X
    .{ .graph = graph_w8a16_rot_bf16_m4_bm16_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m4_bm16_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m4_bm16_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn64_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm16_bn32_ks4_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m4_bm8_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m4_bm8_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m4_bm8_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm8_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm8_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_bf16_m8_bm8_bn32_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f16_m8_bm16_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f16_m8_bm16_bn64_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f16_m8_bm16_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f16_m8_bm16_bn32_ks4_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f32_m8_bm16_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f32_m8_bm16_bn64_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f32_m8_bm16_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_rot_f32_m8_bm16_bn32_ks4_f32, .unserved_math_mode = "mlx_safe" },
    // HW RF row-scale
    .{ .graph = graph_w8a16_hw_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_bn64_ks2_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_bn64_ks2_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_bn32_ks4_f16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_bn32_ks4_f32, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_m3_bn64_ks2_bf16, .unserved_math_mode = "mlx_safe" },
    .{ .graph = graph_w8a16_hw_m3_bn32_ks4_bf16, .unserved_math_mode = "mlx_safe" },
};
