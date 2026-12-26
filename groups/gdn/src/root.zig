// SPDX-License-Identifier: Apache-2.0
//! Public root module for `turbonax_gdn` (PR #6: composable GDN prefill + decode kernels).

pub const graphs = @import("graphs.zig");
pub const common = @import("common.zig");
pub const decode_replay = @import("decode_replay.zig");
pub const rot_and_ab = @import("rot_and_ab.zig");
pub const norm_gate_quant = @import("norm_gate_quant.zig");
pub const norm_gate_rot = @import("norm_gate_rot.zig");
pub const bf16_norm_gate = @import("bf16_norm_gate.zig");
pub const chunk_inplace = @import("chunk_inplace.zig");
pub const decode_1disp = @import("decode_1disp.zig");
pub const verify_1disp = @import("verify_1disp.zig");
pub const wy_prep = @import("wy_prep.zig");
pub const wy_state_out = @import("wy_state_out.zig");
pub const oq4e_decode_step = @import("oq4e_decode_step.zig");

pub const encodeDecodeReplay = decode_replay.encodeDecodeReplay;
pub const DecodeReplaySpec = decode_replay.DecodeReplaySpec;
pub const encodeDecode1DispStrided = decode_1disp.encodeDecode1DispStrided;
pub const encodeDecode1DispStridedFc = decode_1disp.encodeDecode1DispStridedFc;
pub const encodeDecode1DispStridedWithPso = decode_1disp.encodeDecode1DispStridedWithPso;
pub const prewarmDecode1DispTl1Fc = decode_1disp.prewarmDecode1DispTl1Fc;
pub const buildDecode1DispTl1FnConstants = decode_1disp.buildDecode1DispTl1FnConstants;
pub const Decode1DispFcKey = decode_1disp.Decode1DispFcKey;
pub const Decode1DispSpec = decode_1disp.Decode1DispSpec;
pub const encodeVerify1Disp = verify_1disp.encodeVerify1Disp;
pub const encodeVerify1DispWithPso = verify_1disp.encodeVerify1DispWithPso;
pub const Verify1DispSpec = verify_1disp.Verify1DispSpec;
pub const encodeVerify1DispTree = verify_1disp.encodeVerify1DispTree;
pub const encodeVerify1DispTreeWithPso = verify_1disp.encodeVerify1DispTreeWithPso;
pub const Verify1DispTreeSpec = verify_1disp.Verify1DispTreeSpec;
pub const encodeRotAndAb = rot_and_ab.encodeRotAndAb;
pub const encodeRotAndAbParity = rot_and_ab.encodeRotAndAbParity;
pub const RotAndAbSpec = rot_and_ab.RotAndAbSpec;
pub const encodeNormGateQuantPrefill = norm_gate_quant.encodeNormGateQuantPrefill;
pub const NormGateQuantSpec = norm_gate_quant.NormGateQuantSpec;
pub const encodeNormGateQuant = norm_gate_quant.encodeNormGateQuant;
pub const NormGateQuantGenericSpec = norm_gate_quant.NormGateQuantGenericSpec;
pub const encodeNormGateRot = norm_gate_rot.encodeNormGateRot;
pub const encodeNormGateRotFc = norm_gate_rot.encodeNormGateRotFc;
pub const encodeNormGateRotGeneric = norm_gate_rot.encodeNormGateRotGeneric;
pub const encodeNormGateRotGenericFc = norm_gate_rot.encodeNormGateRotGenericFc;
pub const prewarmNormGateRotFc = norm_gate_rot.prewarmNormGateRotFc;
pub const buildNormGateRotFnConstants = norm_gate_rot.buildNormGateRotFnConstants;
pub const NormGateRotFcKey = norm_gate_rot.NormGateRotFcKey;
pub const NormGateRotSpec = norm_gate_rot.NormGateRotSpec;
pub const encodeBf16GdnNormGate = bf16_norm_gate.encodeBf16GdnNormGate;
pub const encodeBf16GdnNormGateFc = bf16_norm_gate.encodeBf16GdnNormGateFc;
pub const prewarmBf16GdnNormGateFc = bf16_norm_gate.prewarmBf16GdnNormGateFc;
pub const buildBf16GdnNormGateFnConstants = bf16_norm_gate.buildBf16GdnNormGateFnConstants;
pub const Bf16GdnNormGateSpec = bf16_norm_gate.Bf16GdnNormGateSpec;
pub const encodeGdnChunk = chunk_inplace.encodeGdnChunk;
pub const GdnChunkSpec = chunk_inplace.GdnChunkSpec;
pub const encodeWyPrepV6 = wy_prep.encodeWyPrepV6;
pub const WyPrepSpec = wy_prep.WyPrepSpec;
pub const encodeWyStateOutV6Dv8 = wy_state_out.encodeWyStateOutV6Dv8;
pub const WyStateOutSpec = wy_state_out.WyStateOutSpec;
pub const encodeOq4eDecodeStep = oq4e_decode_step.encodeOq4eDecodeStep;
pub const Oq4eDecodeStepSpec = oq4e_decode_step.Oq4eDecodeStepSpec;
pub const DispatchResult = common.DispatchResult;
pub const DispatchError = common.DispatchError;

test {
    _ = graphs;
    _ = common;
    _ = decode_replay;
    _ = decode_1disp;
    _ = verify_1disp;
    _ = rot_and_ab;
    _ = norm_gate_quant;
    _ = norm_gate_rot;
    _ = bf16_norm_gate;
    _ = chunk_inplace;
    _ = wy_prep;
    _ = wy_state_out;
    _ = oq4e_decode_step;
}
