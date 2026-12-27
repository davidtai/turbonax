// SPDX-License-Identifier: Apache-2.0
//! Comptime Zig descriptors and operand-list helpers for the unified quant decoder, activation
//! prep, and output epilogue hook layer (`groups/quant/kernels/quant_decoder_hooks.qkh.hpp`).
//!
//! Epic `quicksilver-ai/qwen4#208` Slice 1:
//!   - Single-line Move-C import layout: one `@import("quickgroup_fusion")` line so switching
//!     to `quickfusion` after Move C is a 1-line edit.
//!   - Compile-time Reduction Order Contract (`ReductionOrder` + `assertRowInvariantOrder`, Rule 1).
//!   - Strictly served pack combinations only (`qwen4_oq4e_pack_layout.tsv` — zero dead hooks).
//!   - Zero default field values on every descriptor struct; fail-closed `fromInt` on every enum.
//!   - Rule 2 (no unreachable widths): decode/verify hook widths cover `M = 1..8` ONLY.

const std = @import("std");
const qf = @import("quickgroup_fusion");

const c = qf.contract;

pub const HOOK_HEADER: []const u8 = "quant/quant_decoder_hooks.qkh.hpp";
pub const FWHT_BUTTERFLY_HEADER: []const u8 = "quant/fwht_butterfly.qkh.hpp";

/// Rule 2: decode and speculative-verify paths cover `M = 1..8` only (never `9..16`).
pub const MAX_DECODE_VERIFY_M: u32 = 8;

/// Exact symmetric B256F INT8 quantization scale floor (`1e-20f`, matches `graphs.FLOOR_S`).
pub const DEFAULT_QUANT_SCALE_FLOOR: f32 = 1e-20;

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };
const VT_I8: c.ValueType = .{ .dtype = .int8 };
const VT_U8: c.ValueType = .{ .dtype = .uint8 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };
const VT_U64: c.ValueType = .{ .dtype = .uint64 };

/// Compile-time reduction order tag mirroring `qs_hooks::QsReductionOrder` (Rule 1 as code).
/// `M=1` decode and `M=2..8` verify instantiations of any core must share identical `ReductionOrder`.
pub const ReductionOrder = enum(u32) {
    /// 16 lanes/row, sequential `blk = 0..NB-1` `fma(dot16, ws, acc)` + `xor(1,2,4,8)` sum.
    hint8_b256_lane16_f32 = 0,
    /// 32 lanes/row, `blk4/chunk32` `fma(d0 + d1, ws, acc)` + `simd_sum`.
    hint4l_g16_b256_f32 = 1,
    /// 32 lanes/row, `BLOCK=256` (`VPT=8, GS=64`), sequential `scale * wdot + sum * bias` + `simd_sum`.
    affine_g64_quad32 = 2,
    /// 32 lanes/row, `BLOCK=256` (`VPT=8, GS=128`), sequential `scale * wdot + sum * bias` + `simd_sum`.
    affine_g128_quad32 = 3,
    /// 8 lanes/row, sequential `blk = 0..NB-1` `fma(d0 + d1, ws, acc)` + `xor(1, 2, 4)` sum (HINT8 MoE).
    hint8_b256_lane8_f32 = 4,
    /// 32 lanes/row, `half_sg/sub` block-256 INT8 `fma(dot16, ws, acc)` + `simd_sum` (HINT4L shared MoE).
    hint4l_shared_i8_simd_sum = 5,
    /// 32 lanes/row, 4 contiguous elements/lane (`float4`) summed `x, y, z, w` + `simd_sum` (GDN recurrence).
    gdn_32lane_float4_simd_sum = 6,
    /// 32 lanes/row, 4-way FMA split-KV merge / per-SG gate + epilogue reduction (QSA MergeGate / GateEpi).
    qsa_merge_gate_simd32 = 7,
    /// 32 lanes/row, ascending-key cooperative online-softmax recurrence (QSA DenseVerifyCoop).
    qsa_dense_verify_coop_asc = 8,
    /// 32 lanes/row, block-256 FWHT+RMSNorm + HINT8/HINT4L dot + `simd_sum` (HC L1 HINT8/HINT4L).
    hc_hint_l1_b256_simd32 = 9,
    /// 32 lanes/row, G64 affine Q8 dot + `simd_sum` (HC L1 oQ4e).
    hc_affine_l1_g64_simd32 = 10,
    /// 32 lanes/row, `u2v` register-shuffle `xor(1, 2)` / `xor(4, 8)` reduction (HC L2 HINT8/HINT4L).
    hc_hint_l2_u2v_xor12_xor48 = 11,
    /// 32 lanes/row, `u2v` left-to-right sequential `c = 0..31` + `xor(4, 8)` reduction (HC L2 oQ4e).
    hc_affine_l2_u2v_seq32_xor48 = 12,

    pub fn fromInt(v: u32) c.ParseError!ReductionOrder {
        return std.enums.fromInt(ReductionOrder, v) orelse c.ParseError.UnknownEnumValue;
    }
};

pub const ScaleLayout = enum(u8) {
    block_major = 0,
    row_major = 1,

    pub fn fromInt(v: u8) c.ParseError!ScaleLayout {
        return std.enums.fromInt(ScaleLayout, v) orelse c.ParseError.UnknownEnumValue;
    }
};

/// Strictly served weight decoder variants (zero dead hooks; matches `qwen4_oq4e_pack_layout.tsv`
/// plus HINT8/HINT4L packs). Note: `Q4-G32` is PLE table gather only (`PleGatherCore`), not linear.
pub const WeightDecoderKind = enum(u8) {
    /// HINT8 B256F: linear, HC, GDN, QSA, MoE shared/routed projections on HINT8 packs.
    hint8_b256 = 0,
    /// HINT4L-G16: routed MoE Stage-1/Stage-2 on HINT4L packs (`K=2048/1024`).
    hint4l_g16 = 1,
    /// Affine Q2-G64: load-time quantized LM-head shortlist (`weights.lm_head_q2`, `Q2LmHeadCore`).
    affine_q2_g64 = 2,
    /// Affine Q4-G64: `layers.L.mlp.switch_mlp.{gate,up,down}_proj` + `mtp.layers.0.mlp.switch_mlp.*` (6 tensors).
    affine_q4_g64 = 3,
    /// Affine Q6-G64: `language_model.lm_head` (`248320x2048`, 1 tensor).
    affine_q6_g64 = 4,
    /// Affine Q8-G64: `embed_tokens`, HC `input_mix_weight_{down,up}`/`block_inject`, GDN `in_proj_*`/`out_proj`,
    /// Full-Attn `{q,k,v,o,indexer_qk}_proj`, PLE `{k,v}_proj`, MTP dense (38 tensors).
    affine_q8_g64 = 5,
    /// Affine Q8-G128: `layers.L.mlp.shared_expert.{gate,up,down}_proj` + `mtp.layers.0.mlp.shared_expert.*` (6 tensors).
    affine_q8_g128 = 6,

    pub fn fromInt(v: u8) c.ParseError!WeightDecoderKind {
        return std.enums.fromInt(WeightDecoderKind, v) orelse c.ParseError.UnknownEnumValue;
    }
};

pub const ActPrepKind = enum(u8) {
    bf16_identity = 0,
    fwht256_rot = 1,

    pub fn fromInt(v: u8) c.ParseError!ActPrepKind {
        return std.enums.fromInt(ActPrepKind, v) orelse c.ParseError.UnknownEnumValue;
    }
};

pub const OutEpilogueKind = enum(u8) {
    bf16_identity = 0,
    bf16_rounded_f32 = 1,
    fwht256_rot_bf16 = 2,
    fwht256_quant_i8_bm = 3,
    fwht256_quant_i8_rm = 4,

    pub fn fromInt(v: u8) c.ParseError!OutEpilogueKind {
        return std.enums.fromInt(OutEpilogueKind, v) orelse c.ParseError.UnknownEnumValue;
    }
};

/// Zero-default comptime descriptor for a weight decoder hook in `quant_decoder_hooks.qkh.hpp`.
pub const WeightDecoderDescriptor = struct {
    kind: WeightDecoderKind,
    reduction_order: ReductionOrder,
    cpp_symbol: []const u8,
    header: []const u8,
    bits: u8,
    group_size: u16,
    k_quantum: u16,
    needs_rot: bool,
    has_bias: bool,
    has_mscales: bool,
    scale_layout: ScaleLayout,
    quant_format: ?c.QuantFormat,
    weight_vt: c.ValueType,
    scale_vt: c.ValueType,
    bias_vt: ?c.ValueType,
    mscale_vt: ?c.ValueType,
};

/// Zero-default comptime descriptor for an activation prep hook in `quant_decoder_hooks.qkh.hpp`.
pub const ActPrepDescriptor = struct {
    kind: ActPrepKind,
    cpp_symbol: []const u8,
    header: []const u8,
    needs_rot: bool,
    fwht_block: u16,
    in_vt: c.ValueType,
    out_vt: c.ValueType,
};

/// Zero-default comptime descriptor for an output epilogue hook in `quant_decoder_hooks.qkh.hpp`.
pub const OutEpilogueDescriptor = struct {
    kind: OutEpilogueKind,
    cpp_symbol: []const u8,
    header: []const u8,
    needs_rot: bool,
    emits_scales: bool,
    is_f32_out: bool,
    block_major_scales: bool,
    fwht_block: u16,
    out_vt: c.ValueType,
    scale_vt: ?c.ValueType,
    scale_floor: ?f32,
};

/// Return the canonical descriptor for a served weight decoder hook.
pub fn weightDecoder(comptime kind: WeightDecoderKind) WeightDecoderDescriptor {
    return switch (kind) {
        .hint8_b256 => weightDecoderWithLayout(.hint8_b256, .block_major),
        .hint4l_g16 => weightDecoderWithLayout(.hint4l_g16, .row_major),
        .affine_q2_g64 => .{
            .kind = .affine_q2_g64,
            .reduction_order = .affine_g64_quad32,
            .cpp_symbol = "AffineQ2G64RowDecoder",
            .header = HOOK_HEADER,
            .bits = 2,
            .group_size = 64,
            .k_quantum = 64,
            .needs_rot = false,
            .has_bias = true,
            .has_mscales = false,
            .scale_layout = .row_major,
            .quant_format = .mlx_q2_g64,
            .weight_vt = VT_U32,
            .scale_vt = VT_BF16,
            .bias_vt = VT_BF16,
            .mscale_vt = null,
        },
        .affine_q4_g64 => .{
            .kind = .affine_q4_g64,
            .reduction_order = .affine_g64_quad32,
            .cpp_symbol = "AffineQ4G64RowDecoder",
            .header = HOOK_HEADER,
            .bits = 4,
            .group_size = 64,
            .k_quantum = 64,
            .needs_rot = false,
            .has_bias = true,
            .has_mscales = false,
            .scale_layout = .row_major,
            .quant_format = .mlx_q4_g64,
            .weight_vt = VT_U32,
            .scale_vt = VT_BF16,
            .bias_vt = VT_BF16,
            .mscale_vt = null,
        },
        .affine_q6_g64 => .{
            .kind = .affine_q6_g64,
            .reduction_order = .affine_g64_quad32,
            .cpp_symbol = "AffineQ6G64RowDecoder",
            .header = HOOK_HEADER,
            .bits = 6,
            .group_size = 64,
            .k_quantum = 64,
            .needs_rot = false,
            .has_bias = true,
            .has_mscales = false,
            .scale_layout = .row_major,
            .quant_format = .mlx_q6_g64,
            .weight_vt = VT_U32,
            .scale_vt = VT_BF16,
            .bias_vt = VT_BF16,
            .mscale_vt = null,
        },
        .affine_q8_g64 => .{
            .kind = .affine_q8_g64,
            .reduction_order = .affine_g64_quad32,
            .cpp_symbol = "AffineQ8G64RowDecoder",
            .header = HOOK_HEADER,
            .bits = 8,
            .group_size = 64,
            .k_quantum = 64,
            .needs_rot = false,
            .has_bias = true,
            .has_mscales = false,
            .scale_layout = .row_major,
            .quant_format = .mlx_q8_g64,
            .weight_vt = VT_U32,
            .scale_vt = VT_BF16,
            .bias_vt = VT_BF16,
            .mscale_vt = null,
        },
        .affine_q8_g128 => .{
            .kind = .affine_q8_g128,
            .reduction_order = .affine_g128_quad32,
            .cpp_symbol = "AffineQ8G128RowDecoder",
            .header = HOOK_HEADER,
            .bits = 8,
            .group_size = 128,
            .k_quantum = 128,
            .needs_rot = false,
            .has_bias = true,
            .has_mscales = false,
            .scale_layout = .row_major,
            .quant_format = null,
            .weight_vt = VT_U32,
            .scale_vt = VT_BF16,
            .bias_vt = VT_BF16,
            .mscale_vt = null,
        },
    };
}

/// Return a HINT8 or HINT4L weight decoder descriptor with an explicit scale layout.
pub fn weightDecoderWithLayout(
    comptime kind: WeightDecoderKind,
    comptime layout: ScaleLayout,
) WeightDecoderDescriptor {
    return switch (kind) {
        .hint8_b256 => .{
            .kind = .hint8_b256,
            .reduction_order = .hint8_b256_lane16_f32,
            .cpp_symbol = switch (layout) {
                .block_major => "Hint8B256RowDecoder",
                .row_major => "Hint8B256RmRowDecoder",
            },
            .header = HOOK_HEADER,
            .bits = 8,
            .group_size = 256,
            .k_quantum = 256,
            .needs_rot = true,
            .has_bias = false,
            .has_mscales = false,
            .scale_layout = layout,
            .quant_format = .hint8_h256,
            .weight_vt = VT_I8,
            .scale_vt = VT_F32,
            .bias_vt = null,
            .mscale_vt = null,
        },
        .hint4l_g16 => .{
            .kind = .hint4l_g16,
            .reduction_order = .hint4l_g16_b256_f32,
            .cpp_symbol = switch (layout) {
                .block_major => "Hint4lG16BmRowDecoder",
                .row_major => "Hint4lG16RowDecoder",
            },
            .header = HOOK_HEADER,
            .bits = 4,
            .group_size = 256,
            .k_quantum = 256,
            .needs_rot = true,
            .has_bias = false,
            .has_mscales = true,
            .scale_layout = layout,
            .quant_format = .hint4l_g16_h256,
            .weight_vt = VT_U8,
            .scale_vt = VT_F32,
            .bias_vt = null,
            .mscale_vt = VT_U64,
        },
        else => blk: {
            if (layout != .row_major) {
                @compileError("AffineRowDecoder only supports row_major scales and biases");
            }
            break :blk weightDecoder(kind);
        },
    };
}

/// Compile-time Rule 1 guard: fails compilation if `M=1` and `M=2..8` decoders disagree on `ReductionOrder`.
pub fn assertRowInvariantOrder(
    comptime m1_kind: WeightDecoderKind,
    comptime multi_row_kind: WeightDecoderKind,
) void {
    comptime {
        const a = weightDecoder(m1_kind).reduction_order;
        const b = weightDecoder(multi_row_kind).reduction_order;
        if (a != b) {
            @compileError("Row invariance violation (#84/#204): M=1 and M=2..8 decoders must share identical ReductionOrder");
        }
    }
}

/// Runtime predicate checking Rule 1 reduction-order invariance.
pub fn isRowInvariantOrder(m1_order: ReductionOrder, multi_row_order: ReductionOrder) bool {
    return m1_order == multi_row_order;
}

/// Return the canonical descriptor for an activation prep hook.
pub fn actPrep(comptime kind: ActPrepKind) ActPrepDescriptor {
    return switch (kind) {
        .bf16_identity => .{
            .kind = .bf16_identity,
            .cpp_symbol = "Bf16IdentityActPrep",
            .header = HOOK_HEADER,
            .needs_rot = false,
            .fwht_block = 0,
            .in_vt = VT_BF16,
            .out_vt = VT_F32,
        },
        .fwht256_rot => .{
            .kind = .fwht256_rot,
            .cpp_symbol = "Fwht256RotActPrep",
            .header = HOOK_HEADER,
            .needs_rot = true,
            .fwht_block = 256,
            .in_vt = VT_BF16,
            .out_vt = VT_F32,
        },
    };
}

/// Return the canonical descriptor for an output epilogue hook.
pub fn outEpilogue(comptime kind: OutEpilogueKind) OutEpilogueDescriptor {
    return switch (kind) {
        .bf16_identity => .{
            .kind = .bf16_identity,
            .cpp_symbol = "Bf16IdentityEpilogue",
            .header = HOOK_HEADER,
            .needs_rot = false,
            .emits_scales = false,
            .is_f32_out = false,
            .block_major_scales = false,
            .fwht_block = 0,
            .out_vt = VT_BF16,
            .scale_vt = null,
            .scale_floor = null,
        },
        .bf16_rounded_f32 => .{
            .kind = .bf16_rounded_f32,
            .cpp_symbol = "Bf16RoundedF32Epilogue",
            .header = HOOK_HEADER,
            .needs_rot = false,
            .emits_scales = false,
            .is_f32_out = true,
            .block_major_scales = false,
            .fwht_block = 0,
            .out_vt = VT_F32,
            .scale_vt = null,
            .scale_floor = null,
        },
        .fwht256_rot_bf16 => .{
            .kind = .fwht256_rot_bf16,
            .cpp_symbol = "Fwht256RotEpilogue",
            .header = HOOK_HEADER,
            .needs_rot = true,
            .emits_scales = false,
            .is_f32_out = false,
            .block_major_scales = false,
            .fwht_block = 256,
            .out_vt = VT_BF16,
            .scale_vt = null,
            .scale_floor = null,
        },
        .fwht256_quant_i8_bm => .{
            .kind = .fwht256_quant_i8_bm,
            .cpp_symbol = "Fwht256QuantI8BmEpilogue",
            .header = HOOK_HEADER,
            .needs_rot = true,
            .emits_scales = true,
            .is_f32_out = false,
            .block_major_scales = true,
            .fwht_block = 256,
            .out_vt = VT_I8,
            .scale_vt = VT_F32,
            .scale_floor = DEFAULT_QUANT_SCALE_FLOOR,
        },
        .fwht256_quant_i8_rm => .{
            .kind = .fwht256_quant_i8_rm,
            .cpp_symbol = "Fwht256QuantI8RmEpilogue",
            .header = HOOK_HEADER,
            .needs_rot = true,
            .emits_scales = true,
            .is_f32_out = false,
            .block_major_scales = false,
            .fwht_block = 256,
            .out_vt = VT_I8,
            .scale_vt = VT_F32,
            .scale_floor = DEFAULT_QUANT_SCALE_FLOOR,
        },
    };
}

fn validatedIdent(comptime name: []const u8) []const u8 {
    if (!c.isValidCppIdent(name)) {
        @compileError("invalid C++14/Metal operand identifier: " ++ name);
    }
    return name;
}

fn roBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{
        .name = validatedIdent(name),
        .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } },
        .required = true,
    };
}

fn woBuf(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{
        .name = validatedIdent(name),
        .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } },
        .required = true,
    };
}

/// Comptime operand-list helper for a weight decoder hook with operand prefix `prefix`
/// (e.g. `"w"` -> `w_q`, `w_s`, plus `w_b` for affine or `w_ms` for HINT4L;
/// `"down"` -> `down_q`, `down_s`, `down_b`/`down_ms`).
pub fn weightOperands(
    comptime kind: WeightDecoderKind,
    comptime prefix: []const u8,
) []const c.OperandDecl {
    return comptime blk: {
        const desc = weightDecoder(kind);
        const q_name = prefix ++ "_q";
        const s_name = prefix ++ "_s";
        if (desc.has_mscales) {
            const ms_name = prefix ++ "_ms";
            const ops = [_]c.OperandDecl{
                roBuf(q_name, desc.weight_vt, .row),
                roBuf(ms_name, desc.mscale_vt.?, .group),
                roBuf(s_name, desc.scale_vt, .group),
            };
            break :blk &ops;
        }
        if (desc.has_bias) {
            const b_name = prefix ++ "_b";
            const ops = [_]c.OperandDecl{
                roBuf(q_name, desc.weight_vt, .row),
                roBuf(s_name, desc.scale_vt, .group),
                roBuf(b_name, desc.bias_vt.?, .group),
            };
            break :blk &ops;
        }
        const ops = [_]c.OperandDecl{
            roBuf(q_name, desc.weight_vt, .row),
            roBuf(s_name, desc.scale_vt, .group),
        };
        break :blk &ops;
    };
}

/// Comptime operand-list helper for an output epilogue hook.
/// `scale_name` is ignored when `desc.emits_scales == false` and validated when `true`.
pub fn epilogueOperands(
    comptime kind: OutEpilogueKind,
    comptime out_name: []const u8,
    comptime scale_name: []const u8,
) []const c.OperandDecl {
    return comptime blk: {
        const desc = outEpilogue(kind);
        if (desc.emits_scales) {
            const ops = [_]c.OperandDecl{
                woBuf(out_name, desc.out_vt, .row),
                woBuf(scale_name, desc.scale_vt.?, .block),
            };
            break :blk &ops;
        }
        const ops = [_]c.OperandDecl{
            woBuf(out_name, desc.out_vt, .row),
        };
        break :blk &ops;
    };
}

/// Comptime operand-list concatenation helper so block cores (`hc`, `gdn`, `qsa`, `moe`, `lm_head`)
/// can compose base operands + `weightOperands(...)` + `epilogueOperands(...)` with zero boilerplate.
pub fn concatOperands(
    comptime a: []const c.OperandDecl,
    comptime b: []const c.OperandDecl,
) []const c.OperandDecl {
    return comptime blk: {
        const out = a[0..a.len].* ++ b[0..b.len].*;
        break :blk &out;
    };
}

/// Rule 2 guard: decode / speculative-verify row counts are strictly `1..8` (never `0` or `9..16`).
pub fn decodeVerifyMValid(m_rows: u32) bool {
    return m_rows >= 1 and m_rows <= MAX_DECODE_VERIFY_M;
}

/// Validate `K` divisibility for a served weight decoder hook at runtime or comptime.
pub fn validateKAlignment(kind: WeightDecoderKind, k_dim: u32) bool {
    const q: u32 = switch (kind) {
        .hint8_b256, .hint4l_g16 => 256,
        .affine_q2_g64, .affine_q4_g64, .affine_q6_g64, .affine_q8_g64 => 64,
        .affine_q8_g128 => 128,
    };
    return k_dim > 0 and (k_dim % q) == 0;
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

fn assertZeroDefaults(comptime T: type) void {
    const si = @typeInfo(T).@"struct";
    inline for (si.field_attrs, si.field_names) |fa, fname| {
        if (fa.default_value_ptr != null) {
            @compileError("descriptor struct " ++ @typeName(T) ++ " field '" ++ fname ++ "' must have zero default");
        }
    }
}

test "decoder_hooks: all descriptor structs enforce zero defaults" {
    comptime {
        assertZeroDefaults(WeightDecoderDescriptor);
        assertZeroDefaults(ActPrepDescriptor);
        assertZeroDefaults(OutEpilogueDescriptor);
    }
}

test "decoder_hooks: enums fail closed on unknown integer values" {
    try std.testing.expectEqual(ReductionOrder.hint8_b256_lane16_f32, try ReductionOrder.fromInt(0));
    try std.testing.expectEqual(ReductionOrder.affine_g128_quad32, try ReductionOrder.fromInt(3));
    try std.testing.expectEqual(ReductionOrder.hint8_b256_lane8_f32, try ReductionOrder.fromInt(4));
    try std.testing.expectEqual(ReductionOrder.hint4l_shared_i8_simd_sum, try ReductionOrder.fromInt(5));
    try std.testing.expectEqual(ReductionOrder.gdn_32lane_float4_simd_sum, try ReductionOrder.fromInt(6));
    try std.testing.expectEqual(ReductionOrder.hc_affine_l2_u2v_seq32_xor48, try ReductionOrder.fromInt(12));
    try std.testing.expectError(c.ParseError.UnknownEnumValue, ReductionOrder.fromInt(13));

    try std.testing.expectEqual(ScaleLayout.block_major, try ScaleLayout.fromInt(0));
    try std.testing.expectEqual(ScaleLayout.row_major, try ScaleLayout.fromInt(1));
    try std.testing.expectError(c.ParseError.UnknownEnumValue, ScaleLayout.fromInt(2));

    try std.testing.expectEqual(WeightDecoderKind.hint8_b256, try WeightDecoderKind.fromInt(0));
    try std.testing.expectEqual(WeightDecoderKind.affine_q8_g128, try WeightDecoderKind.fromInt(6));
    try std.testing.expectError(c.ParseError.UnknownEnumValue, WeightDecoderKind.fromInt(7));

    try std.testing.expectEqual(ActPrepKind.bf16_identity, try ActPrepKind.fromInt(0));
    try std.testing.expectEqual(ActPrepKind.fwht256_rot, try ActPrepKind.fromInt(1));
    try std.testing.expectError(c.ParseError.UnknownEnumValue, ActPrepKind.fromInt(2));

    try std.testing.expectEqual(OutEpilogueKind.bf16_identity, try OutEpilogueKind.fromInt(0));
    try std.testing.expectEqual(OutEpilogueKind.fwht256_quant_i8_rm, try OutEpilogueKind.fromInt(4));
    try std.testing.expectError(c.ParseError.UnknownEnumValue, OutEpilogueKind.fromInt(5));
}

test "decoder_hooks: served weight decoders, reduction orders, C++ symbols, and operand lists" {
    // Strictly 7 served variants (HINT8, HINT4L, Q2G64 shortlist, Q4G64, Q6G64, Q8G64, Q8G128).
    try std.testing.expectEqual(@as(usize, 7), std.enums.values(WeightDecoderKind).len);

    inline for (std.enums.values(WeightDecoderKind)) |kind| {
        const desc = weightDecoder(kind);
        try std.testing.expect(c.isValidCppIdent(desc.cpp_symbol));
        try std.testing.expectEqualStrings(HOOK_HEADER, desc.header);
        try std.testing.expect(desc.k_quantum == desc.group_size);
        comptime assertRowInvariantOrder(kind, kind);

        const ops = weightOperands(kind, "w");
        if (desc.has_mscales) {
            try std.testing.expectEqual(@as(usize, 3), ops.len);
            try std.testing.expectEqualStrings("w_q", ops[0].name);
            try std.testing.expectEqualStrings("w_ms", ops[1].name);
            try std.testing.expectEqualStrings("w_s", ops[2].name);
        } else if (desc.has_bias) {
            try std.testing.expectEqual(@as(usize, 3), ops.len);
            try std.testing.expectEqualStrings("w_q", ops[0].name);
            try std.testing.expectEqualStrings("w_s", ops[1].name);
            try std.testing.expectEqualStrings("w_b", ops[2].name);
        } else {
            try std.testing.expectEqual(@as(usize, 2), ops.len);
            try std.testing.expectEqualStrings("w_q", ops[0].name);
            try std.testing.expectEqualStrings("w_s", ops[1].name);
        }
    }

    try std.testing.expect(isRowInvariantOrder(
        weightDecoder(.affine_q8_g64).reduction_order,
        weightDecoder(.affine_q6_g64).reduction_order,
    ));
    try std.testing.expect(!isRowInvariantOrder(
        weightDecoder(.hint8_b256).reduction_order,
        weightDecoder(.hint4l_g16).reduction_order,
    ));
    try std.testing.expect(!isRowInvariantOrder(
        weightDecoder(.affine_q8_g64).reduction_order,
        weightDecoder(.affine_q8_g128).reduction_order,
    ));

    const h8_rm = weightDecoderWithLayout(.hint8_b256, .row_major);
    try std.testing.expectEqualStrings("Hint8B256RmRowDecoder", h8_rm.cpp_symbol);
    try std.testing.expectEqual(ScaleLayout.row_major, h8_rm.scale_layout);

    const h4_bm = weightDecoderWithLayout(.hint4l_g16, .block_major);
    try std.testing.expectEqualStrings("Hint4lG16BmRowDecoder", h4_bm.cpp_symbol);
    try std.testing.expectEqual(ScaleLayout.block_major, h4_bm.scale_layout);
}

test "decoder_hooks: act prep and output epilogue descriptors + operand lists" {
    const ap_id = actPrep(.bf16_identity);
    try std.testing.expectEqualStrings("Bf16IdentityActPrep", ap_id.cpp_symbol);
    try std.testing.expect(!ap_id.needs_rot);

    const ap_rot = actPrep(.fwht256_rot);
    try std.testing.expectEqualStrings("Fwht256RotActPrep", ap_rot.cpp_symbol);
    try std.testing.expect(ap_rot.needs_rot);
    try std.testing.expectEqual(@as(u16, 256), ap_rot.fwht_block);

    const epi_bf16 = outEpilogue(.bf16_identity);
    try std.testing.expectEqualStrings("Bf16IdentityEpilogue", epi_bf16.cpp_symbol);
    try std.testing.expectEqual(@as(usize, 1), epilogueOperands(.bf16_identity, "y_out", "unused").len);

    const epi_f32 = outEpilogue(.bf16_rounded_f32);
    try std.testing.expectEqualStrings("Bf16RoundedF32Epilogue", epi_f32.cpp_symbol);
    try std.testing.expect(epi_f32.is_f32_out);
    try std.testing.expect(epi_f32.out_vt.eql(VT_F32));
    try std.testing.expectEqual(@as(usize, 1), epilogueOperands(.bf16_rounded_f32, "logits", "unused").len);

    const epi_rot = outEpilogue(.fwht256_rot_bf16);
    try std.testing.expectEqualStrings("Fwht256RotEpilogue", epi_rot.cpp_symbol);
    try std.testing.expect(epi_rot.needs_rot);
    try std.testing.expect(!epi_rot.emits_scales);
    try std.testing.expectEqual(@as(usize, 1), epilogueOperands(.fwht256_rot_bf16, "x_rot", "unused").len);

    const epi_qbm = outEpilogue(.fwht256_quant_i8_bm);
    try std.testing.expectEqualStrings("Fwht256QuantI8BmEpilogue", epi_qbm.cpp_symbol);
    try std.testing.expect(epi_qbm.emits_scales);
    try std.testing.expect(epi_qbm.block_major_scales);
    try std.testing.expectEqual(DEFAULT_QUANT_SCALE_FLOOR, epi_qbm.scale_floor.?);
    const qbm_ops = epilogueOperands(.fwht256_quant_i8_bm, "x_q", "x_s");
    try std.testing.expectEqual(@as(usize, 2), qbm_ops.len);
    try std.testing.expectEqualStrings("x_q", qbm_ops[0].name);
    try std.testing.expectEqualStrings("x_s", qbm_ops[1].name);

    const epi_qrm = outEpilogue(.fwht256_quant_i8_rm);
    try std.testing.expectEqualStrings("Fwht256QuantI8RmEpilogue", epi_qrm.cpp_symbol);
    try std.testing.expect(!epi_qrm.block_major_scales);

    const combined = concatOperands(weightOperands(.affine_q8_g64, "down"), epilogueOperands(.bf16_identity, "y_out", "unused"));
    try std.testing.expectEqual(@as(usize, 4), combined.len);
    try std.testing.expectEqualStrings("down_q", combined[0].name);
    try std.testing.expectEqualStrings("down_s", combined[1].name);
    try std.testing.expectEqualStrings("down_b", combined[2].name);
    try std.testing.expectEqualStrings("y_out", combined[3].name);
}

test "decoder_hooks: Rule 2 decode/verify width guard (M = 1..8 only) and K alignment" {
    try std.testing.expect(!decodeVerifyMValid(0));
    var m: u32 = 1;
    while (m <= 8) : (m += 1) {
        try std.testing.expect(decodeVerifyMValid(m));
    }
    try std.testing.expect(!decodeVerifyMValid(9));
    try std.testing.expect(!decodeVerifyMValid(16));

    try std.testing.expect(!validateKAlignment(.hint8_b256, 0));
    try std.testing.expect(!validateKAlignment(.hint8_b256, 128));
    try std.testing.expect(validateKAlignment(.hint8_b256, 2048));
    try std.testing.expect(validateKAlignment(.affine_q6_g64, 64));
    try std.testing.expect(!validateKAlignment(.affine_q8_g128, 64));
    try std.testing.expect(validateKAlignment(.affine_q8_g128, 128));
}
