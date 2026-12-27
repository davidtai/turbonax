// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_quant` (composable H=256 FWHT rotation + block-256 symmetric int8 quantizers).

pub const graphs = @import("graphs.zig");
pub const f3_graphs = @import("f3_graphs.zig");
pub const f3_rules = @import("f3_rules.zig");
pub const f3_dispatch = @import("f3_dispatch.zig");
pub const common = @import("common.zig");
pub const hint8_rot = @import("hint8_rot.zig");
pub const quant_b256 = @import("quant_b256.zig");
pub const hint8_convert = @import("hint8_convert.zig");
pub const decoder_hooks = @import("quant_decoder_hooks");
pub const pack = @import("turbonax_pack");
pub const hint8_format = @import("hint8_format");
pub const sign_lut = @import("sign_lut");

pub const Format = hint8_format.Format;
pub const Scale = hint8_format.Scale;
pub const Side = hint8_format.Side;
pub const maxHad = hint8_format.maxHad;
pub const parseFormat = hint8_format.parse;
pub const armsFor = hint8_format.armsFor;
pub const RetrofitSource = hint8_format.RetrofitSource;

pub const encodeHint8Rot = hint8_rot.encodeHint8Rot;
pub const encodeHint8RotFc = hint8_rot.encodeHint8RotFc;
pub const prewarmHint8RotGenericFc = hint8_rot.prewarmHint8RotGenericFc;
pub const buildHint8RotGenericFnConstants = hint8_rot.buildHint8RotGenericFnConstants;
pub const Hint8RotSpec = hint8_rot.Hint8RotSpec;
pub const encodeQuantB256 = quant_b256.encodeQuantB256;
pub const encodeQuantB256Fc = quant_b256.encodeQuantB256Fc;
pub const prewarmQuantB256GenericFc = quant_b256.prewarmQuantB256GenericFc;
pub const buildQuantB256GenericFnConstants = quant_b256.buildQuantB256GenericFnConstants;
pub const QuantB256Spec = quant_b256.QuantB256Spec;
pub const QuantB256Variant = quant_b256.QuantB256Variant;
pub const encodeQuantSmallMB256 = quant_b256.encodeQuantSmallMB256;
pub const QuantSmallMB256Spec = quant_b256.QuantSmallMB256Spec;
pub const encodeQuantSmallMRf = f3_dispatch.encodeQuantSmallMRf;
pub const encodeQuantSmallMRfFc = f3_dispatch.encodeQuantSmallMRfFc;
pub const prewarmQuantSmallMRfFc = f3_dispatch.prewarmQuantSmallMRfFc;
pub const QuantSmallMRfSpec = f3_dispatch.QuantSmallMRfSpec;
pub const encodeQuantSmallMB256Generic = f3_dispatch.encodeQuantSmallMB256Generic;
pub const encodeQuantSmallMB256GenericFc = f3_dispatch.encodeQuantSmallMB256GenericFc;
pub const prewarmQuantSmallMB256GenericFc = f3_dispatch.prewarmQuantSmallMB256GenericFc;
pub const QuantSmallMB256GenericSpec = f3_dispatch.QuantSmallMB256GenericSpec;
pub const encodeQuantI8 = f3_dispatch.encodeQuantI8;
pub const encodeQuantI8Fc = f3_dispatch.encodeQuantI8Fc;
pub const prewarmQuantI8Fc = f3_dispatch.prewarmQuantI8Fc;
pub const QuantF3Spec = f3_dispatch.QuantF3Spec;
pub const encodeHint8RotH = f3_dispatch.encodeHint8RotH;
pub const encodeHint8RotHFc = f3_dispatch.encodeHint8RotHFc;
pub const prewarmHint8RotH64Fc = f3_dispatch.prewarmHint8RotH64Fc;
pub const prewarmHint8RotHFc = f3_dispatch.prewarmHint8RotHFc;
pub const Hint8RotHSpec = f3_dispatch.Hint8RotHSpec;
pub const encodeConvertBank = hint8_convert.encodeConvertBank;
pub const ConvertBankSpec = hint8_convert.ConvertBankSpec;
pub const ConvertBankSource = hint8_convert.ConvertBankSource;
pub const encodeConvertLinear = hint8_convert.encodeConvertLinear;
pub const ConvertLinearSpec = hint8_convert.ConvertLinearSpec;
pub const ConvertLinearSource = hint8_convert.ConvertLinearSource;
pub const ConvertLayout = hint8_convert.ConvertLayout;
pub const ConvertFormat = hint8_convert.ConvertFormat;
pub const linearFormat = hint8_convert.linearFormat;
pub const DispatchResult = common.DispatchResult;
pub const DispatchError = common.DispatchError;

pub const ReductionOrder = decoder_hooks.ReductionOrder;
pub const WeightDecoderKind = decoder_hooks.WeightDecoderKind;
pub const WeightDecoderDescriptor = decoder_hooks.WeightDecoderDescriptor;
pub const ScaleLayout = decoder_hooks.ScaleLayout;
pub const ActPrepKind = decoder_hooks.ActPrepKind;
pub const ActPrepDescriptor = decoder_hooks.ActPrepDescriptor;
pub const OutEpilogueKind = decoder_hooks.OutEpilogueKind;
pub const OutEpilogueDescriptor = decoder_hooks.OutEpilogueDescriptor;
pub const weightDecoder = decoder_hooks.weightDecoder;
pub const weightDecoderWithLayout = decoder_hooks.weightDecoderWithLayout;
pub const assertRowInvariantOrder = decoder_hooks.assertRowInvariantOrder;
pub const isRowInvariantOrder = decoder_hooks.isRowInvariantOrder;
pub const actPrep = decoder_hooks.actPrep;
pub const outEpilogue = decoder_hooks.outEpilogue;
pub const weightOperands = decoder_hooks.weightOperands;
pub const epilogueOperands = decoder_hooks.epilogueOperands;
pub const concatOperands = decoder_hooks.concatOperands;
pub const decodeVerifyMValid = decoder_hooks.decodeVerifyMValid;
pub const validateKAlignment = decoder_hooks.validateKAlignment;

test {
    _ = graphs;
    _ = f3_graphs;
    _ = f3_rules;
    _ = f3_dispatch;
    _ = common;
    _ = hint8_rot;
    _ = quant_b256;
    _ = hint8_convert;
    _ = decoder_hooks;
}

test "turbonax_quant exports Format, RetrofitSource, and sign_lut" {
    const std = @import("std");
    const fmt = Format.hint8(2048) orelse return error.MissingHint8Format;
    try std.testing.expectEqual(@as(u32, 256), fmt.h);
    try std.testing.expectEqual(@as(u32, 256), fmt.b);
    const src_tag: RetrofitSource = .mxfp8;
    try std.testing.expectEqual(RetrofitSource.mxfp8, src_tag);
    try std.testing.expectEqual(sign_lut.table_words, sign_lut.sign_words.len);
}
