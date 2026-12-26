// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_quant` (composable H=256 FWHT rotation + block-256 symmetric int8 quantizers).

pub const graphs = @import("graphs.zig");
pub const pkg_e_graphs = @import("pkg_e_graphs.zig");
pub const pkg_e_dispatch = @import("pkg_e_dispatch.zig");
pub const common = @import("common.zig");
pub const hint8_rot = @import("hint8_rot.zig");
pub const quant_b256 = @import("quant_b256.zig");
pub const hint8_convert = @import("hint8_convert.zig");
pub const hint8_format = @import("hint8_format");
pub const sign_lut = @import("sign_lut");

pub const Format = hint8_format.Format;
pub const Scale = hint8_format.Scale;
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
pub const encodeQuantSmallMRf = pkg_e_dispatch.encodeQuantSmallMRf;
pub const encodeQuantSmallMRfWithPso = pkg_e_dispatch.encodeQuantSmallMRfWithPso;
pub const QuantSmallMRfSpec = pkg_e_dispatch.QuantSmallMRfSpec;
pub const encodeQuantSmallMB256Generic = pkg_e_dispatch.encodeQuantSmallMB256Generic;
pub const QuantSmallMB256GenericSpec = pkg_e_dispatch.QuantSmallMB256GenericSpec;
pub const encodeQuantGeneral = pkg_e_dispatch.encodeQuantGeneral;
pub const encodeQuantGeneralWithPso = pkg_e_dispatch.encodeQuantGeneralWithPso;
pub const QuantGenSpec = pkg_e_dispatch.QuantGenSpec;
pub const QuantGenMeta = pkg_e_dispatch.QuantGenMeta;
pub const encodeHint8RotGeneral = pkg_e_dispatch.encodeHint8RotGeneral;
pub const encodeHint8RotGeneralWithPso = pkg_e_dispatch.encodeHint8RotGeneralWithPso;
pub const Hint8RotGeneralSpec = pkg_e_dispatch.Hint8RotGeneralSpec;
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

test {
    _ = graphs;
    _ = pkg_e_graphs;
    _ = pkg_e_dispatch;
    _ = common;
    _ = hint8_rot;
    _ = quant_b256;
    _ = hint8_convert;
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
