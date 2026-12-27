// SPDX-License-Identifier: Apache-2.0
//! N4 SHA-256 golden reference fixtures for unified KGDAG parity gates.
//!
//! Every digest below was recorded directly on Commit 4 (`14aacf5b`) on local Apple Silicon
//! Metal 4.0 GPU from the exact pre-cutover legacy kernels (prior to Commit 5 deletion of
//! the 96 superseded legacy graphs) on identical deterministic test inputs.
//!
//! These fixtures are verified whenever the GPU parity suite runs (`gpu-moe-unified-parity`,
//! `gpu-gdn-unified-parity`, `gpu-qsa-unified-parity`, `gpu-hc-unified-parity`); CPU-only CI
//! skips GPU tests.

const std = @import("std");

pub const HexDigest = [64]u8;

pub fn tensorBytes(t: anytype) []const u8 {
    const ptr: [*]const u8 = @ptrCast(t.hostPtr().?);
    return ptr[0..t.nbytes()];
}

pub const Stream = struct {
    h: std.crypto.hash.sha2.Sha256 = std.crypto.hash.sha2.Sha256.init(.{}),

    pub fn updateBytes(self: *Stream, bytes: []const u8) void {
        self.h.update(bytes);
    }

    pub fn updateSlice(self: *Stream, comptime T: type, slice: []const T) void {
        self.h.update(std.mem.sliceAsBytes(slice));
    }

    pub fn updateTensor(self: *Stream, t: anytype) void {
        self.h.update(tensorBytes(t));
    }

    pub fn finalHex(self: *Stream) HexDigest {
        var digest: [32]u8 = undefined;
        self.h.final(&digest);
        return std.fmt.bytesToHex(digest, .lower);
    }
};

pub fn hashSlice(comptime T: type, slice: []const T) HexDigest {
    var s: Stream = .{};
    s.updateSlice(T, slice);
    return s.finalHex();
}

pub fn hashTensor(t: anytype) HexDigest {
    var s: Stream = .{};
    s.updateTensor(t);
    return s.finalHex();
}

pub const Entry = struct { key: []const u8, sha256: *const HexDigest };

pub const GOLDEN = [_]Entry{
    .{ .key = "moe_h4_main_routed_act", .sha256 = "2b376634801b9847b1b04a629671d41c31ac157db9f0878fa5d7be1425cfd72a" },
    .{ .key = "moe_h4_main_shared_act", .sha256 = "c30a59a626a9e54ba52cf7f8a387938f258f26ae6c16295f4558a9d82b5a3a6c" },
    .{ .key = "moe_h4_main_out", .sha256 = "b7ddd6e5bcfc0adc54132a897e026b873e15edcd0c9b4ec80939207d49143171" },
    .{ .key = "moe_h4_matrix_all_equal_7", .sha256 = "3987286b7f41ad26abb765f0735c531877976ee5ba947a5dfc6dfe4038da4988" },
    .{ .key = "moe_h4_matrix_zero_shared", .sha256 = "1243cf2f116baf7a7d13884810509cdcb7e1239265595b6ba850f9e7b8b15faf" },
    .{ .key = "moe_h4_matrix_four_shared", .sha256 = "ce3939cdc0da0fe8035a4f17b6b85428a129ab401728f1cafda2b727a30c09b9" },
    .{ .key = "moe_h4_matrix_eight_shared", .sha256 = "3e1a677d826eaff6a7a4e24eed22804ad0286827adbdd62b9382dba33919b5fb" },
    .{ .key = "moe_h4_matrix_oor_with_inf_nan", .sha256 = "1b21b580b775afcedb97c4a208dc08f6922b21faa312d99639e761ebd9d54784" },
    .{ .key = "moe_h4_matrix_oor_finite_scores", .sha256 = "9567f9df2c8e7c64f869ffb73e2d32428b5e22f659a2d2e0312c03f1c1fb9296" },
    .{ .key = "moe_h4_ns256", .sha256 = "7def6489576a1505db959ed066475cef68c79296b0aeda7631c3d9612ff5377c" },
    .{ .key = "moe_h4_cancel", .sha256 = "e59024b39816722a60e21fe9a6d7a1ab0eea2a561121b2685d0628ffaaa14d02" },
    .{ .key = "gdn_ng_bf16_m1", .sha256 = "c247965a48ca6a1bfe0d3713f936b35cf1a6598503917f25b62702bff730700e" },
    .{ .key = "gdn_ng_bf16_m7", .sha256 = "aeb7a46ae49f642f976e0a7b3a46399369cb5f9c0782e16cdd1a20c6d80f0936" },
    .{ .key = "gdn_ng_bf16_m64", .sha256 = "17f3ed7d611c6f0bc74625880bd43e15c31aa221a9446525e48efacaad2266d0" },
    .{ .key = "gdn_ng_rot_m1", .sha256 = "aa1c17c941d42e4e0be1c2fa658d74326b18d78c4118c46651557ee2991df90c" },
    .{ .key = "gdn_ng_rot_m4", .sha256 = "d3ea545fb25e345ec049558d4e6a98cbb50d75fdff43b541d5bd4c3cbbc41387" },
    .{ .key = "gdn_ng_rot_m8", .sha256 = "f65ae9e58eab4543cb290d95f406d9e317f5a02ee2bcd03b34c102eb4d31cef1" },
    .{ .key = "gdn_ng_quant_m17_xq", .sha256 = "77a32d7aae4a7e92d3d4d1cfbcaf8fca6988d869a262af90928e3b6188b3c944" },
    .{ .key = "gdn_ng_quant_m17_xs", .sha256 = "f9c88d33c9e1005577035094e33effcc0b00be2b3a145910e1ab8cc9e6a4d324" },
    .{ .key = "gdn_ng_quant_m128_xq", .sha256 = "43d2f5f7e57c67dfa63d46d001d2d02ec48d077e30bd5ae11d1bdd7394eef3db" },
    .{ .key = "gdn_ng_quant_m128_xs", .sha256 = "daf89ab1dec5b16f2c1531d55971d21c3ef9f88fb0da2b7d90d85969d01c49b5" },
    .{ .key = "gdn_dec_tl1", .sha256 = "37e7780953225d0fd1c933e62a03ee45ee2314c774404ad51563b5327d3f980f" },
    .{ .key = "gdn_dec_tl8", .sha256 = "5e70053024de147f6f4f1a652b6b8595b664c6c847bff26e6b18bee1b04a6289" },
    .{ .key = "gdn_ver_tree_tl3_br", .sha256 = "12c472735cfa22722f09a33062ad36f8898074079aecb17bafeb5ed6794ff6b2" },
    .{ .key = "gdn_ver_tree_tl3_hb", .sha256 = "12c472735cfa22722f09a33062ad36f8898074079aecb17bafeb5ed6794ff6b2" },
    .{ .key = "gdn_ver_tree_tl4_br", .sha256 = "ad2dd01ef357077eafbd5150da3d1e67b8f1e17cf02f06f7fcc7a078971f9156" },
    .{ .key = "gdn_ver_tree_tl4_hb", .sha256 = "269a3a41dcfe9752adb94a0a8c75ea7de8098d8fe391597e57cc86f3b7e981ab" },
    .{ .key = "gdn_ver_tree_tl5_br", .sha256 = "5504104df3340b23f0f82f5a3f24ff64418c62309fb1fd9a1f5151338238066e" },
    .{ .key = "gdn_ver_tree_tl5_hb", .sha256 = "3f071edf7b265fecb35cd5eb91b657e256978f77bfdc9c60bf8c605a2cb5d1dc" },
    .{ .key = "gdn_ver_tree_tl6_br", .sha256 = "5e792354d92af93368f64a872ec347563f52d847b4edc520daa700c31d408433" },
    .{ .key = "gdn_ver_tree_tl6_hb", .sha256 = "bcf95fac838ff84e2a3f31801415481ecd2c566ab123387c7a224c85d3f2dbe7" },
    .{ .key = "gdn_ver_tree_tl7_br", .sha256 = "f018cf4d112faab17b25e822c9cb0b2532b497deee6c928bed4e0d07e00c6b78" },
    .{ .key = "gdn_ver_tree_tl7_hb", .sha256 = "c2dd135f84c368a988c2d4650e3f9a738612ea3ae1f359c224c567f18aa84340" },
    .{ .key = "gdn_ver_tree_tl8_br", .sha256 = "b40f38bb538a084548abc5016c45e6ab134a70441d0ef336ddab5ef19c4f464a" },
    .{ .key = "gdn_ver_tree_tl8_hb", .sha256 = "35a44693408300557d5b6b53aef6397c9ee523aba2b36a793b21770ac1f010df" },
    .{ .key = "gdn_ver_lin_tl2", .sha256 = "60fbd8a453e25b41715bd64b3ff25c2659fb06a04d1454ec69d309b8cf1cd5c9" },
    .{ .key = "gdn_ver_lin_tl3", .sha256 = "65bfafe0946f03855b01d9f71c1be942fe8ab023bdfcf7adad78965b5d23e27e" },
    .{ .key = "gdn_ver_lin_tl4", .sha256 = "9c5ff2ad48cf29d0fe0ac18e73d6eca2391259f8ae1d67eadf95d38d73a1769a" },
    .{ .key = "gdn_ver_lin_tl5", .sha256 = "a81da1ae677a7a1fa55a79e4f24adb057466a510f8e442b33ec9bbc23359f54c" },
    .{ .key = "gdn_ver_lin_tl6", .sha256 = "e6108db163ef72e7599b4a3899b150be0fd319c6c855bd1245bb0fa3446f3eaa" },
    .{ .key = "gdn_ver_lin_tl7", .sha256 = "9be0d0a5cd861d4138099c21b9b20d8c93ce8afc442a32d97b9459bf105bda0e" },
    .{ .key = "gdn_ver_lin_tl8", .sha256 = "25a3e29b42256ada453f46fc5cea44e6ecd2c699f70aab5c4aeecc78f108eb34" },
    .{ .key = "gdn_mut_tree_tl8", .sha256 = "2e3cc6611e40e038e0d7f2b57c0a6faf3c2a584f1711289e558f4ea9df4b3404" },
    .{ .key = "gdn_layout_dec_tl1", .sha256 = "cdf44c2a03b95283e06fac24651aa91edbe93ff37108403fee71f95334bd2b5b" },
    .{ .key = "gdn_layout_dec_tl8", .sha256 = "e0db0dce5b263a141758d3613f8f553453ebb9dab137273d30c2220be118de83" },
    .{ .key = "gdn_layout_ver_lin_tl4", .sha256 = "4e314ea51b106e661a32b393ab8a25184358b13c2c03514d48f4e4149b7cb155" },
    .{ .key = "gdn_layout_ver_tree_tl8", .sha256 = "178a627f6026ba9bd35a2f5493b1ddfa2d8c3e37b64888251ad73b0ec0bc5df7" },
    .{ .key = "gdn_layout_quant_m17_xq", .sha256 = "5ec43b751a4ece112da68db55f9b0a27a115a4c9acffa008269c0e99252a8606" },
    .{ .key = "gdn_layout_quant_m17_xs", .sha256 = "25021b18403fc7371d24995ca5c2b9d279409db6076b09b106b9d4beacc45e74" },
    .{ .key = "gdn_layout_quant_m128_xq", .sha256 = "f2f86aabe7c0a18fe667b2c98c1a82a0049b9e59f0427554cc5725868a937ff1" },
    .{ .key = "gdn_layout_quant_m128_xs", .sha256 = "7541a2c4d8c53b3a61396bad5b859399eb83ebc27deed8c3a5819efa64fbc6c4" },
    .{ .key = "gdn_nan_finite_m17", .sha256 = "a9b0037ed0bf8fe0f6236f154b2e14eefb34f8d613a039e061518fc8cbeeda51" },
    .{ .key = "gdn_nan_finite_m128", .sha256 = "08280425c6a06fe42479276fd2c67aada6e2b5562005814fb1c85b9e6a8f7803" },
    .{ .key = "gdn_cancel_ng_bf16_m1", .sha256 = "f158155c1f13d422d340b64d4d74d348919740b65dabe065c384dc53cd88c52e" },
    .{ .key = "gdn_cancel_ng_rot_m1", .sha256 = "a259de3cb84c0f95f1c176f855d3fef1c845822649345735bd2eefc8a6e61b22" },
    .{ .key = "gdn_cancel_ng_bf16_m8", .sha256 = "636dc9b4fa6cbc830a44e4bf90baed173f0b026af4db8f42f041e3093265e22d" },
    .{ .key = "gdn_cancel_ng_rot_m8", .sha256 = "a964030f64f3541879808ec970c26c249344fd4ab72819b88ddd47bc40ca6dc5" },
    .{ .key = "gdn_cancel_ng_xq_m17", .sha256 = "983a142e8951fb05c960a9baba0d011c8d5bc93b5f489d8e4318a40bb702414e" },
    .{ .key = "gdn_cancel_ng_xs_m17", .sha256 = "49efea11b080fdac908b22f498c6db48a1fe620a38731df0979e5326211551b7" },
    .{ .key = "gdn_cancel_ng_xq_m64", .sha256 = "da8e03b79b7c0df42ae6dc1b54535b244d3ef1f7991bfba397ba29808eb4edc5" },
    .{ .key = "gdn_cancel_ng_xs_m64", .sha256 = "b5f6629ca571a93f9af2052759e79d6656c7745095bd890d235b016adc5b057e" },
    .{ .key = "gdn_cancel_dec_tl1", .sha256 = "e9037bbbb62b6f11c312e2caec1e7d0e3dd3ba0f6cdf28e3710293122386516c" },
    .{ .key = "gdn_cancel_dec_tl8", .sha256 = "c68f10f57d936f21a7b74e207131646dd9f55629ba76773fd7353c4c33f72e91" },
    .{ .key = "gdn_cancel_ver_lin_tl4", .sha256 = "f8bc3e49a80f6824ea8ef69fcb993f16b2f57eb22924d75cbe1367efe3f87971" },
    .{ .key = "qsa_mg_m1_ns64_bf16", .sha256 = "636df86cde4bb8cc914d9dd51be411a40bdf3b8adde8d19683d05ba83fe1b9fb" },
    .{ .key = "qsa_mg_m1_ns64_rot", .sha256 = "bfa50c1c7eed7f025bb71621b3ffc3eaeb2665b4da00ae7b1aad05b05e236e31" },
    .{ .key = "qsa_mg_m1_ns65_bf16", .sha256 = "37f66a1609b8f7dfda8038be36bf7b99b4ff8e958e815b0775ebe595a85d9c3d" },
    .{ .key = "qsa_mg_m1_ns65_rot", .sha256 = "d1e1ec83b3eb9e1d94f8eec0ffade3ec9f67bf3481798d9e3acd2108967b9b11" },
    .{ .key = "qsa_mg_m4_ns65_bf16", .sha256 = "58f1df2a9dd0c43cb832c22bf205eb3acd2adcfaceb4d95e03f0660042eac446" },
    .{ .key = "qsa_mg_m4_ns65_rot", .sha256 = "b0d0f1eec346cdca0d6b8a1ca833636f42ecd2205346c71266f42c38b259ac3f" },
    .{ .key = "qsa_mg_m8_ns65_bf16", .sha256 = "1ae2dd8d5841507a373f51613232480e13156c92e3f21205d9f6e078b46917dc" },
    .{ .key = "qsa_mg_m8_ns65_rot", .sha256 = "8aad4e2ad5d90cd05f22fa5b44ab08dcd0626c9b6df40df046f99d304563abc2" },
    .{ .key = "qsa_mg_m9_ns65_bf16", .sha256 = "cd222763b135b301e31b95ef0efabe3c153e3f1af1d3308cca601335e01fb987" },
    .{ .key = "qsa_mg_m9_ns65_rot", .sha256 = "215357d7f2f20579c71b8c7fce70c6ee3aa6eed2d931a4fa7f165ab75d9a7b4a" },
    .{ .key = "qsa_mg_m12_ns65_bf16", .sha256 = "fb3be21e7537ff809c17ef7450c10e295ddf2fe83f1e5568db6b03222cb7693f" },
    .{ .key = "qsa_mg_m12_ns65_rot", .sha256 = "c86baa43c54035aa86c65297c243a7c153d6d573e82ad75ff9b935d82a45118a" },
    .{ .key = "qsa_mg_m16_ns65_bf16", .sha256 = "b9607dca0535768ba531e8d36c8cda7f2dce61f87f04c009c225d1785cbf7383" },
    .{ .key = "qsa_mg_m16_ns65_rot", .sha256 = "aecf64b456dc2fbf0a599b39bb545bbbaf1fc3f57f4787b0024c6777765c1fcd" },
    .{ .key = "qsa_ge_m1_bf16", .sha256 = "7ae3ea0251052bf5420b8ca550a488ca77661001a0684fd1a24a622abf96bd74" },
    .{ .key = "qsa_ge_m1_rot", .sha256 = "3d8169ba62c8f97709467c9bd5665ad272febc9f7d7a6f00df3ae1c564053e1f" },
    .{ .key = "qsa_ge_m1_xq", .sha256 = "0fd4ce2364bced9845dca9fe8fa0e7d3c7d9fb594eaa661f74ee1dd04c7b5067" },
    .{ .key = "qsa_ge_m1_xs", .sha256 = "5806a3d541e5fef5f050c60c8be99373ffbbfb0234d9952b2e13eb70f2d4f98c" },
    .{ .key = "qsa_ge_m7_bf16", .sha256 = "acc62668dcdccf500f7250b4ce7b22e3f76326d1198b8dcb7bb979d63ab1b8b1" },
    .{ .key = "qsa_ge_m7_rot", .sha256 = "f5d0e273a10e8fe3f88835368f882082725995fa141c49234b1a5625ef62b630" },
    .{ .key = "qsa_ge_m7_xq", .sha256 = "8d8d5251e31b96fa218a5e20d6fd052cc929254c392a34d2291d2db40c705f73" },
    .{ .key = "qsa_ge_m7_xs", .sha256 = "e6dd6c898648abded0d5da000ff5ff2efc0c8647a520384b6f680a32954126bb" },
    .{ .key = "qsa_ge_m32_bf16", .sha256 = "09370a4fed6101b1fad5a83893c6dbf7205ff6672655f1e5420c5f19052c8168" },
    .{ .key = "qsa_ge_m32_rot", .sha256 = "4f1e56645f4b30697e0fdedfe53caf59178b7d7014e31bdfecd8f199f0d7c00f" },
    .{ .key = "qsa_ge_m32_xq", .sha256 = "b64390201ba66638e1a874bda53f4a32baf562be8e4e9c296a27e4a4a71a208a" },
    .{ .key = "qsa_ge_m32_xs", .sha256 = "f83d60cfa75c2c150b17e479b4e5bef246d000848bb2b3fd73a6db885958febe" },
    .{ .key = "qsa_sdpa_kv17_m1_bf16", .sha256 = "eb83ec8b5d1903a136ecf7bdf5750b94ffa5e32f3730aad4d19d3ebbe7fd1f48" },
    .{ .key = "qsa_sdpa_kv17_m1_rot", .sha256 = "b6d6ceae9e6b3ae5ce1180620d3b0f46e69bb19ba77dea2c2dd901974839f4d3" },
    .{ .key = "qsa_sdpa_kv255_m4_bf16", .sha256 = "cf58ee5318e2cae424efd112de97075f5f239e6a56507ef703d7c2676c6f23c8" },
    .{ .key = "qsa_sdpa_kv255_m4_rot", .sha256 = "933221498503e542a2b1302ef819edb699517a29a494c64228a4ee9b6d08335d" },
    .{ .key = "qsa_sdpa_kv128_m9_bf16", .sha256 = "1b026358af3fdab6443711fe7dd4aad9355c3cc4e98def9a03ef63bdbd8911a1" },
    .{ .key = "qsa_sdpa_kv128_m9_rot", .sha256 = "7cc0f966a5103202ff620162663da9ce22ded521b3d766dff67b69871455a530" },
    .{ .key = "qsa_sdpa_kv128_m12_bf16", .sha256 = "57576aedf0e254b0805f4f5cf7cb0c33f816adab2822d2a52c712152a81a429b" },
    .{ .key = "qsa_sdpa_kv128_m12_rot", .sha256 = "aef20debbf2a63351d4d2799a9690cb6d8e8692dd5d804d68bd77f5b57062a2d" },
    .{ .key = "qsa_sdpa_kv128_m16_bf16", .sha256 = "bf44cbd1f1acebc30605875e38a79b27acad3ba99acebacce783429db4b3f97a" },
    .{ .key = "qsa_sdpa_kv128_m16_rot", .sha256 = "7412ba739350ea6747203a73c93173920edb891cfe6ad333ef8ad4fd7f0c6ac1" },
    .{ .key = "qsa_sdpa_kv1022_m4_bf16", .sha256 = "e5684fdbac2aaaf597cafad8e6b41d972f007874bd13c482cc070dd3ba12282c" },
    .{ .key = "qsa_sdpa_kv1022_m4_rot", .sha256 = "3ba5c1526de7f5256fc7637ec0dfe22245f53653b9b514980809d6a25393e488" },
    .{ .key = "qsa_sdpa_kv1020_m8_bf16", .sha256 = "244126b95eddcbd1f25a2a0d93cd29cc8a8586617270db9e3850f83ab88a6b0a" },
    .{ .key = "qsa_sdpa_kv1020_m8_rot", .sha256 = "3c2025a3ce8e95debe29a58638137b9de9233ab023d6deac562b71e4b6722928" },
    .{ .key = "qsa_sdpa_kv1020_m9_bf16", .sha256 = "f33de649565d520ebb4350f6ffc2ccaa5fd30ad3d1b7060d71827d5900fb335c" },
    .{ .key = "qsa_sdpa_kv1020_m9_rot", .sha256 = "daa9b4d1ff8645efae50cd8c90a81f926351f1f73df143fc87d62029cc152da1" },
    .{ .key = "qsa_sdpa_kv1020_m12_bf16", .sha256 = "f0db065fadac6e816260c3871ec346a69cdc95b18414356eee8e1d13175e6146" },
    .{ .key = "qsa_sdpa_kv1020_m12_rot", .sha256 = "19bc218232071ce3a0b9e87b88ebb83473145450b5bec9c79e73865040969aa7" },
    .{ .key = "qsa_sdpa_kv1020_m16_bf16", .sha256 = "3f70dacbcc80cc9544e2729c30108c90af016fbfeb2737ac3101a34f65c9dcd3" },
    .{ .key = "qsa_sdpa_kv1020_m16_rot", .sha256 = "ff0c2da2be505a5478a6ed3a338b16693538e5c69946f0ba4c01b4411fbb8d9f" },
    .{ .key = "qsa_sdpa_kv1024_m4_bf16", .sha256 = "466a1f4247936b2e96509fdaa790a6da922896b6315598e11faf9bd8af700d1c" },
    .{ .key = "qsa_sdpa_kv1024_m4_rot", .sha256 = "92f8d8dcf453e5258ce505579c287b909558ced3068da30cefec1e891cfe8c0f" },
    .{ .key = "qsa_sdpa_kv2040_m1_bf16", .sha256 = "679ab6b12499be891d850fba0412e77845b126a553a52e01540b2201021ec923" },
    .{ .key = "qsa_sdpa_kv2040_m1_rot", .sha256 = "12014db287d0eb16df50b07726499d6efb2bf30f4e34c459a59744d1d7919f24" },
    .{ .key = "qsa_sdpa_kv2040_m8_bf16", .sha256 = "3e174eda77ac9f015f7bae0fb14e3d632cda37e2e091ab0bdfcb2b57d10e7f7c" },
    .{ .key = "qsa_sdpa_kv2040_m8_rot", .sha256 = "414e92024cb728f432345db2b88de2624b15455d4f1ebccf9372c5b42b44e120" },
    .{ .key = "qsa_sdpa_kv2040_m9_bf16", .sha256 = "2a37d2cc5635475de95bbfdef088ff04e41f6847b442733764b661f654df513b" },
    .{ .key = "qsa_sdpa_kv2040_m9_rot", .sha256 = "1fdc0a435575b5007525b1920d8992523b04bb992395337b8c25a6c7b75e275d" },
    .{ .key = "qsa_sdpa_kv2040_m12_bf16", .sha256 = "8302434099ce6ff977bac0994284c2a6be3cf325420601c227ea1a118081afd1" },
    .{ .key = "qsa_sdpa_kv2040_m12_rot", .sha256 = "790f3a8163d0f8125d1f455f73ebdf412124e29edbf15c30e7efb1a09fc08cf4" },
    .{ .key = "qsa_sdpa_kv2040_m16_bf16", .sha256 = "9672d49790cea5b30e82801e42f662101bd1dc4dba59433c30932d48ef9703dd" },
    .{ .key = "qsa_sdpa_kv2040_m16_rot", .sha256 = "92f2df95d40383877f96887c7f24b1f5bf9e62011df3f30702e4e01dd2f0d398" },
    .{ .key = "qsa_sdpa_kv2048_m8_bf16", .sha256 = "621dc5ea91ee4377563677433450b215d9c01c32e65ea0b5af8be6c20f10b9cb" },
    .{ .key = "qsa_sdpa_kv2048_m8_rot", .sha256 = "3f0c5ddc28c1bc5b7e345f32a070f1300b60620d6f8a27955f9888267f04775f" },
    .{ .key = "qsa_f2_kv200_bf16", .sha256 = "5a08cabfb554ba99fed1aab53369473116f4a27c18f81775b40ec490953a5cce" },
    .{ .key = "qsa_f2_kv200_rot", .sha256 = "3577d132edd79ffb6414cb54d28f46148ed7a9f70da1a4c31b8438150140bcbc" },
    .{ .key = "qsa_f2_kv1020_rot", .sha256 = "5acd1b47e95ea3e7760ddf25ca58a7d82b3add856cca807778d8a215c7d6065f" },
    .{ .key = "qsa_f2_kv2040_rot", .sha256 = "624bcb30cee96d559683d5298b028cb51f48eae7c8c27c6f6834cefca957ae51" },
    .{ .key = "qsa_dkv_s1", .sha256 = "2dd6c383635bdfddc77a0c3180b0da07399c245fddaf3cf586a058840cc3df6b" },
    .{ .key = "qsa_dkv_s4", .sha256 = "b36abb52e3438385a79c19abac18520f22aedb9306cbe4d8f1d94668c2ddbcdc" },
    .{ .key = "qsa_dkv_s8", .sha256 = "7884f1bae9a04c673faf3bf5507c342595411acb3f341b1dbea3293dafbb738a" },
    .{ .key = "qsa_cancel_mg_m1_bf16", .sha256 = "cf4ca5997c68fa6e3b41e94d432ee15e95548d9c0514c208c6cdf97a7608344b" },
    .{ .key = "qsa_cancel_mg_m1_rot", .sha256 = "5b209797d5164b23849bd6a630e078fe99df1fa2bf8cbadce04518edc6075a4a" },
    .{ .key = "qsa_cancel_mg_m8_bf16", .sha256 = "79126c726358c02c329f571ea1e914a073dac0d48abdf9bbafb97771390c6826" },
    .{ .key = "qsa_cancel_mg_m8_rot", .sha256 = "a201e3b2e7de737b857186b3b3d1628c9feb3b6f578a644c15854262361fa310" },
    .{ .key = "qsa_cancel_mg_m12_bf16", .sha256 = "782d77dcea7ec5a048aa28f80b6f868339e1dca3f28317e21b585154f5bc4644" },
    .{ .key = "qsa_cancel_mg_m12_rot", .sha256 = "0580c2b114f06778dff51c04939ae17d4b631512cac307d086e99fc84a02ce12" },
    .{ .key = "qsa_cancel_ge_m8_bf16", .sha256 = "48f3c70423743997e97858e570041db55f4643bb1f9f63c2991bd16cbc511da5" },
    .{ .key = "qsa_cancel_ge_m8_rot", .sha256 = "5cfc32b071133dfed061c060a2194625cc1ba384897acd4fc18a547671c6c95c" },
    .{ .key = "qsa_cancel_ge_m8_xq", .sha256 = "6267d35a4a63c8cb372c46561082cb3a281fb72d24b14b5c08823d6c36691833" },
    .{ .key = "qsa_cancel_ge_m8_xs", .sha256 = "b025ce77fd8f87c644943dd4bd8b59a06030824da2c96b1d69e5ec326700b240" },
    .{ .key = "qsa_cancel_ge_m32_bf16", .sha256 = "04bf1d2ceb7e06e14e2821ae40e9cace252a24099cad7e42ecf567d1a43d167f" },
    .{ .key = "qsa_cancel_ge_m32_rot", .sha256 = "b08d628f545364f95fc8897eb8988aa355603469d121877795e4bf7cc89a6b1c" },
    .{ .key = "qsa_cancel_ge_m32_xq", .sha256 = "a1f4517edf63ad74e15f6941473ea176bed2b1bff9d4129295100349fa5691ba" },
    .{ .key = "qsa_cancel_ge_m32_xs", .sha256 = "4ef65dc9b3f4e15f82e11a954a20f0aa5348538e21aac153559bd3b6a6ad21fa" },
    .{ .key = "qsa_cancel_sdpa_kv128_m8_bf16", .sha256 = "c8e5e856893ff47e1fc6179b61d0be2ec1249f31f9a9905848b929c0759b9f70" },
    .{ .key = "qsa_cancel_sdpa_kv128_m8_rot", .sha256 = "6d7e5014c2f88de69a80926bca3704c6c907ef4f0a654cfda2067ac626942d22" },
    .{ .key = "qsa_cancel_sdpa_kv1020_m12_bf16", .sha256 = "c80c1907a5ef69ab838acd9780f7a50ac8c433edc982104cd834cb1ca7bab8e0" },
    .{ .key = "qsa_cancel_sdpa_kv1020_m12_rot", .sha256 = "8dd5bb9a67266a08fd45d2e3ffa7cb9166c749c1155b4b18b16218b78b10fd58" },
    .{ .key = "qsa_cancel_sdpa_kv2040_m8_bf16", .sha256 = "0adbd1a1c8735e22835846f8bd0c9155bd0d590fb58b5790107c632cf36f403d" },
    .{ .key = "qsa_cancel_sdpa_kv2040_m8_rot", .sha256 = "05355f6346bea7524f736d9eb02ee5c335ee657e93366f005e55e7aa1eb4428c" },
    .{ .key = "hc_t1_h8_m1_w0_i0", .sha256 = "cf78111f9ef2f38ae6162af82f83b1b3934e5454921dca18b375719dd783db67" },
    .{ .key = "hc_t1_h8_m1_w0_i1", .sha256 = "a0262f4594892db150ce5d14c0bf455592a83ec96eecaf24bdf1aa105bc0e8fb" },
    .{ .key = "hc_t1_h8_m1_w1_i0", .sha256 = "ece23f732e116fbef0b27eeed4942cbe5248fbbe5d8dfcab2cb6e0a45e75d0c3" },
    .{ .key = "hc_t1_h8_m1_w1_i1", .sha256 = "c3b5c53cd80c381d768d63ad8a599d41c0467e9979791573321fc48d838141c8" },
    .{ .key = "hc_t1_h8_m2_w0_i0", .sha256 = "9c640765d7c69dc28cdcb87e68c844a1eeacfe91dc5b166ae1f8434ea240ff70" },
    .{ .key = "hc_t1_h8_m2_w0_i1", .sha256 = "e180bd3e3291197fe1eac82fb93204d27ed2c701e7faf56ae26feb4a2bdf391a" },
    .{ .key = "hc_t1_h8_m2_w1_i0", .sha256 = "6c1183ea4786819198b3241d35625d18b9b6d1dea65a88af8d810f31a6c14f83" },
    .{ .key = "hc_t1_h8_m2_w1_i1", .sha256 = "4ec35386b63f5ca75b8ed5f8ca2f51fbcda73254faafa1b2d2d17a00a61e1d23" },
    .{ .key = "hc_t1_h8_m3_w0_i0", .sha256 = "30c2a2522fca3a3a7657787f3d0bcd119a4347fffd00457b0fff7f604625f927" },
    .{ .key = "hc_t1_h8_m3_w0_i1", .sha256 = "ae9d380aa1064fb984e61876d60d7f514b2ea478b6ccb3198eaf6d527eaae146" },
    .{ .key = "hc_t1_h8_m3_w1_i0", .sha256 = "d79a1fecddca8ecf8823bf8d5adb4429d50577366f7f5bbd56f11e039a5544cd" },
    .{ .key = "hc_t1_h8_m3_w1_i1", .sha256 = "189f0acd5c0fdd82da262ac24417cc79a0c044d08941703a88e982d630e526b1" },
    .{ .key = "hc_t1_h8_m4_w0_i0", .sha256 = "8d022181f290d71297948120f568cc0c940039c83fb9537c90ad7b845f3183b7" },
    .{ .key = "hc_t1_h8_m4_w0_i1", .sha256 = "949a285f275b5d9e40a7616b4f3324b389f27739a54a501eddda3ea3ae358315" },
    .{ .key = "hc_t1_h8_m4_w1_i0", .sha256 = "d8a38b307c0f25a964f85884c98caf05fe5b9d0b52ebd7a3475cd84f3775e088" },
    .{ .key = "hc_t1_h8_m4_w1_i1", .sha256 = "5d8deb4466cd1d6258d17006b6361232987ba4ee934f2b48fbdd93769bdbe45c" },
    .{ .key = "hc_t1_h8_m5_w0_i0", .sha256 = "314ab70f55b123c149819cd46b9ad9773e8cb460e00e0bc235c139aa6675a1ca" },
    .{ .key = "hc_t1_h8_m5_w0_i1", .sha256 = "3a424594743c8193384fc01d7d2eb31d0aeb690e1d4317bbcf2f4016164893ff" },
    .{ .key = "hc_t1_h8_m5_w1_i0", .sha256 = "549802a0465d1c77b37ecab635df1ef1d62dc38e1555ce98ee0ccda73b3a34d8" },
    .{ .key = "hc_t1_h8_m5_w1_i1", .sha256 = "3204133cdf3d21de05c2cb952695aab26d1158016b3be656d2e96d7afe906784" },
    .{ .key = "hc_t1_h8_m6_w0_i0", .sha256 = "287a343e96f60d1f58300e8c42d4ac16ae418d2dc054f1f657fa14b69f01e8a4" },
    .{ .key = "hc_t1_h8_m6_w0_i1", .sha256 = "889223d196cccc1f2f2fe5017fa957cd598445dfc01706a382a1bb2d237ca375" },
    .{ .key = "hc_t1_h8_m6_w1_i0", .sha256 = "9bf1ff9336162c6a21b1f3574b23241edeab8855bf8d832e0fa77b84becef318" },
    .{ .key = "hc_t1_h8_m6_w1_i1", .sha256 = "e3322ccc0e7ccc81069295d08da3fa63130e9d27c4eedbd15ff049ef0d173a6d" },
    .{ .key = "hc_t1_h8_m7_w0_i0", .sha256 = "3472aa64b24173befda505ab61742b31359984f99c467b4695a8b736f25f80a4" },
    .{ .key = "hc_t1_h8_m7_w0_i1", .sha256 = "fff5e0826e3a3fe641a1cb99fde22ebde648b66b2a1b2c3a3d0397d7f43768b5" },
    .{ .key = "hc_t1_h8_m7_w1_i0", .sha256 = "b1a809a0fccf35cb00789b83ca0120cf66fb26b4073be4fdc7d0c1b0030c8060" },
    .{ .key = "hc_t1_h8_m7_w1_i1", .sha256 = "c655d05ae15456401e2a8c5b2c26935b3f4857053175581c32b6d8f37f7888b8" },
    .{ .key = "hc_t1_h8_m8_w0_i0", .sha256 = "03e97d4baf0ed65ace2c1728df87e2b572d744042b46dea120636b37d5c96c50" },
    .{ .key = "hc_t1_h8_m8_w0_i1", .sha256 = "5bf3eeb6c3969717a149657da8563090c6b0aa388072f0384ae2396753d9efaf" },
    .{ .key = "hc_t1_h8_m8_w1_i0", .sha256 = "7efdfff917c9e8cea959c05d748ab1aa8bcfd031096b0bb7ca59dd1fc7714100" },
    .{ .key = "hc_t1_h8_m8_w1_i1", .sha256 = "8605a5e7f51d1c424f2a9a60a8c03c52b6e05de46b3febfd43f456f97d417040" },
    .{ .key = "hc_t1_q8_m1_w0_i0", .sha256 = "c4588819ee62db736a2c41164100da4e8db8af5f097f0b6a2ab1ef13ab372828" },
    .{ .key = "hc_t1_q8_m1_w0_i1", .sha256 = "100647c0b276bae352cbee61aa117fe5b07bf9b5e405e479b42c765022124180" },
    .{ .key = "hc_t1_q8_m1_w1_i0", .sha256 = "69ead18c26e75aa4b5a51ad27477b049f47b7399e26d4be7bc08012c9b69ac71" },
    .{ .key = "hc_t1_q8_m1_w1_i1", .sha256 = "fe1f37de67794c8662ef387b21eb4af1756e2c09ea421e0bf3455c332f517af0" },
    .{ .key = "hc_t1_q8_m2_w0_i0", .sha256 = "11bd48fea5ec1f3a5db35895cac3ebf749517fcaace8c5fc614f4e9a73e3eb94" },
    .{ .key = "hc_t1_q8_m2_w0_i1", .sha256 = "75c7c55e26cf742695e29bd43fbbf55b2e252426bdc6f87d9a7dd6ac07f7d201" },
    .{ .key = "hc_t1_q8_m2_w1_i0", .sha256 = "e3168edeb549ff9a01553e7350406ba1091e018bd343eaca35d4da04c08a0826" },
    .{ .key = "hc_t1_q8_m2_w1_i1", .sha256 = "6c062857ce9770dd19f3d0fc54f52cda98bb8fca0521b4b519da971c7eacfc8d" },
    .{ .key = "hc_t1_q8_m3_w0_i0", .sha256 = "906d2ea90057e6bb29bd602de68d323ccccdfcc133d089fd1ee9255f2323965a" },
    .{ .key = "hc_t1_q8_m3_w0_i1", .sha256 = "c4fbe6a56cb287c9730fdaf1d0b3cb2914d24ea99a257c04229a225032cb0c1d" },
    .{ .key = "hc_t1_q8_m3_w1_i0", .sha256 = "1efde93f804c5b13afe34debee46c61618a4f3452f489b046e6e90e706bfc4a6" },
    .{ .key = "hc_t1_q8_m3_w1_i1", .sha256 = "0a3b94cae291675ae1b7a9dbd0d344c683026ea78dc04c3c23d94d05d131fbee" },
    .{ .key = "hc_t1_q8_m4_w0_i0", .sha256 = "90a024490dcaa6031aa018a172e85e495cf21e40d8f80d09b67f4238121b09b8" },
    .{ .key = "hc_t1_q8_m4_w0_i1", .sha256 = "0213050abfb4a206719e6ba12155fd710b1614c4c9fb2fd5dc4a5d4f38e5923b" },
    .{ .key = "hc_t1_q8_m4_w1_i0", .sha256 = "a7badabe9951c80547f91a0c85684118cea1900e79cc1b1607d61a4f2715c303" },
    .{ .key = "hc_t1_q8_m4_w1_i1", .sha256 = "aae61428ff504ba0b823f0dc063b0a2368173494dc0e83ea20d4988a90ea32c6" },
    .{ .key = "hc_t1_q8_m5_w0_i0", .sha256 = "56dd29fbc31cbeab251ce50144542f865ee78193c53a1d2c2d9a6c4b57c552e1" },
    .{ .key = "hc_t1_q8_m5_w0_i1", .sha256 = "8cc246e9b3973bebc8dcb8d86b2ac0cce1469f2eaf9b09a960feb97c0fff610b" },
    .{ .key = "hc_t1_q8_m5_w1_i0", .sha256 = "7b00d96164351a81e426f55307e403086d3844e494991024d0e657c73163599b" },
    .{ .key = "hc_t1_q8_m5_w1_i1", .sha256 = "be414792ee5affcb5ae24010f0fde962e2a4b84b11136052f89e536aa8805ba4" },
    .{ .key = "hc_t1_q8_m6_w0_i0", .sha256 = "8c7df8ff40fae02792f0b37cd842cf4d8307021fbd7b2d34b0b09efab3e01598" },
    .{ .key = "hc_t1_q8_m6_w0_i1", .sha256 = "6261cf8f2d4b4e633b32727eac67635d99d78c991a1547ba19a42080fc4294ba" },
    .{ .key = "hc_t1_q8_m6_w1_i0", .sha256 = "f822c7a0fd1d928b94baf75c68c805b4aa8929fabb06ed40540903b43c4a1c35" },
    .{ .key = "hc_t1_q8_m6_w1_i1", .sha256 = "2789ccb355110b8f17b362fc7658149d2a0c25a2685b7c61cf73d4d3a78419dc" },
    .{ .key = "hc_t1_q8_m7_w0_i0", .sha256 = "618d7a2037ec83b37073aa8381f7645db07bf1de5eaaf6a2f98bc709ffcc3745" },
    .{ .key = "hc_t1_q8_m7_w0_i1", .sha256 = "3467a4cc9d6b5ebb14aae147b5d64d7a2e07ffb5d19de3ef06846f91169c63d2" },
    .{ .key = "hc_t1_q8_m7_w1_i0", .sha256 = "ba30e82c95dc1ca3fd25d3a8a093ac501b467d8180406f7f88f0739ba2ae2187" },
    .{ .key = "hc_t1_q8_m7_w1_i1", .sha256 = "d9eed598c22f72dfcfde873938cf1f8dbd2717e1e6118ee3c4fca21c439446b9" },
    .{ .key = "hc_t1_q8_m8_w0_i0", .sha256 = "e4c894401271b4c5efe801f1dbb52ffffc7c62faa7058ccbca03daff04daa781" },
    .{ .key = "hc_t1_q8_m8_w0_i1", .sha256 = "57600d22a9912c88d3166c142072720e374cd3d4ea20d4ec0a90cd17760a8927" },
    .{ .key = "hc_t1_q8_m8_w1_i0", .sha256 = "6aa5ad2d61a55980af51dac1e225bae434f8622ac9d2286b76ec38b18c20b818" },
    .{ .key = "hc_t1_q8_m8_w1_i1", .sha256 = "e1504411bf1aed7909fc5b2b79f6e742e30e3501b2df459a5bea62ebff520e51" },
    .{ .key = "hc_t2_s0_hint8_w0_i0", .sha256 = "67429ee987ef1b867e4be394360816c43b4112ae829dc0734c776f33198f72d0" },
    .{ .key = "hc_t2_s0_hint8_w0_i1", .sha256 = "eb692e23ef21545c2f5b29768eac62fe28576a0e21ebdcac36997adce51c9236" },
    .{ .key = "hc_t2_s0_hint8_w1_i0", .sha256 = "61f644b772833be8c39752458b582b3c6d6e0eced31d306053f2cd17b66dcd52" },
    .{ .key = "hc_t2_s0_hint8_w1_i1", .sha256 = "ee596b09d90ff11ed8bce775454906b992b5ed97803fe7e8785eef98a9a6ec14" },
    .{ .key = "hc_t2_s0_q8g64_w0_i0", .sha256 = "999ea79f1408fe09166eab47994790a5b39a3b7d4576c16a519541462cad6485" },
    .{ .key = "hc_t2_s0_q8g64_w0_i1", .sha256 = "e3d09ad1b8bb9d48763b410183559ed1b2dc3876d05cecd9ae9c7bff1549082a" },
    .{ .key = "hc_t2_s0_q8g64_w1_i0", .sha256 = "68269d00eaae31013421a1c59dd9faad1aec950e899bae7a5c564b54ec2b76f1" },
    .{ .key = "hc_t2_s0_q8g64_w1_i1", .sha256 = "d415c5ba51e93685b4250496161b3ae8ae8e653278263061a136bf7a698995ec" },
    .{ .key = "hc_t2_s1_hint8_w0_i0", .sha256 = "8bef2deb9112a6c16239753cc64941fe853601a17edafb945512fdda767b92b0" },
    .{ .key = "hc_t2_s1_hint8_w0_i1", .sha256 = "e09fc463e75f138b6641761c6455ebe26f177d7d08d7c3e98066f2627b59a2e8" },
    .{ .key = "hc_t2_s1_hint8_w1_i0", .sha256 = "39ae5ca8cf74a9b0b1a593cc0823ff22c7ebd33dd5b42d56a3279cc00808b2e5" },
    .{ .key = "hc_t2_s1_hint8_w1_i1", .sha256 = "e459b64212b7982406dbdde6065b1c1ce9677e22d80b781cdfd3ebe45cec8118" },
    .{ .key = "hc_t2_s1_q8g64_w0_i0", .sha256 = "7dbd9adf9169c5848bc392c01fffd060658509398ca5b7a42f6a0e9655f2e92e" },
    .{ .key = "hc_t2_s1_q8g64_w0_i1", .sha256 = "1e2f732dfebcce700ad7bd71451bf9dd4fc207bc14f0b68b24606fd4136453b5" },
    .{ .key = "hc_t2_s1_q8g64_w1_i0", .sha256 = "f48cb98d5bb715ef5cd95b6200f56743384e3b184ba9be5ae5daa9513daf8ef7" },
    .{ .key = "hc_t2_s1_q8g64_w1_i1", .sha256 = "fbded9fa0ac7cad5aa9d808adacc006f23f362c9123827aa87f7645a4482b4e7" },
    .{ .key = "hc_t2_s2_hint8_w0_i0", .sha256 = "757e34d2015517143b47168a32af1e9500b8e0be90c8d591307f3a7bce57aa2f" },
    .{ .key = "hc_t2_s2_hint8_w0_i1", .sha256 = "cc55e8ae884b910b8e67e8a605e8f9e3d48dbc48974f77decf5459bd95e479a1" },
    .{ .key = "hc_t2_s2_hint8_w1_i0", .sha256 = "da221fd2a87101fad5ad8abd35aa602af3e1c75c08207fc8f91f00e67464574b" },
    .{ .key = "hc_t2_s2_hint8_w1_i1", .sha256 = "ee31bc22bf4d9a2750c1a629fc88362b598909b53715e26f0d61809a011c8e8b" },
    .{ .key = "hc_t2_s2_q8g64_w0_i0", .sha256 = "d8884576e50617f79fbab0931a617fcd76288fb1ff1888ad2b0573ace362e64e" },
    .{ .key = "hc_t2_s2_q8g64_w0_i1", .sha256 = "d56de3f6142fcc30278b7a29ab2193d22ebf9ae7f8e027d1aef6dca7088180fd" },
    .{ .key = "hc_t2_s2_q8g64_w1_i0", .sha256 = "7767997a00b14e8f09107bfaccdbccc461863c4f494eb9b08edc1f16abc552ee" },
    .{ .key = "hc_t2_s2_q8g64_w1_i1", .sha256 = "b9fc77a3808ea086bede7c640de99a53efa79f08f02d86eea0785445256af087" },
    .{ .key = "hc_t2_s3_hint8_w0_i0", .sha256 = "570acdc54b0696ab601ccc3fda3df2398548efef0ec88847140d7d8daac46033" },
    .{ .key = "hc_t2_s3_hint8_w0_i1", .sha256 = "81adf7d75578548b89a08bcce41276d3e708cb7f6cab0bcfc7b876e0492f4429" },
    .{ .key = "hc_t2_s3_hint8_w1_i0", .sha256 = "cc9acffea1745a9ff46978ab84c842bfb20ab47e799dd61e6bcd3d267f444ce7" },
    .{ .key = "hc_t2_s3_hint8_w1_i1", .sha256 = "72034053a689deb6336af160a1118af5c8b1e56ccf8062c17c9970d0da49f780" },
    .{ .key = "hc_t2_s3_q8g64_w0_i0", .sha256 = "2ea29c17b4ce23eccc3a6c290e19dbec9bc8aaf8420a161f3ee4281ddc34480c" },
    .{ .key = "hc_t2_s3_q8g64_w0_i1", .sha256 = "6e8b33e93a12e3b1e703e1388404904b5129e77ab66ea497afa9d4634d91e32f" },
    .{ .key = "hc_t2_s3_q8g64_w1_i0", .sha256 = "f066d67b194000a114af7cc7d73d82af9f93c316536da5b53ad025d4b46e6b41" },
    .{ .key = "hc_t2_s3_q8g64_w1_i1", .sha256 = "aa4a73d271db37517379e1202118bca07352050f7f2b8cb7927dcc517842f75e" },
    .{ .key = "hc_t3_r0_hint8_w0_i0", .sha256 = "1ff3d315b141e738ec48be3f793185055975ae668d429e9f94c122f9c78ba4d8" },
    .{ .key = "hc_t3_r0_hint8_w0_i1", .sha256 = "69c3b42810d29d39d6b0ad577694be4bdffb48a940581942100453624992b633" },
    .{ .key = "hc_t3_r0_hint8_w1_i0", .sha256 = "d6845577018f11b38b6011f23375d364ddd290b1a12c886d654aceacfdcb29c5" },
    .{ .key = "hc_t3_r0_hint8_w1_i1", .sha256 = "33de4357069b32349360c830d0a1efea838e95d16d9dc693178c7efbdb310ced" },
    .{ .key = "hc_t3_r0_q8g64_w0_i0", .sha256 = "19b3945d39b26694a7700e7ee7b135432aa0d481baa270722d895bbbcbbb6c21" },
    .{ .key = "hc_t3_r0_q8g64_w0_i1", .sha256 = "0a2e161bf23c38b44aaf254d4e6e92aecd90be0ad04c1f8eb88342c1d264f3dc" },
    .{ .key = "hc_t3_r0_q8g64_w1_i0", .sha256 = "d47b3a0984f8c8fd0ec0fc9c7c347fdd96177f92f273836e8739636857af295e" },
    .{ .key = "hc_t3_r0_q8g64_w1_i1", .sha256 = "4162e8ad83c8d248c3be52c7022e821cf74dd831bba9e6f446cc6b6a7715025b" },
    .{ .key = "hc_t3_r1_hint8_w0_i0", .sha256 = "5d8975b7c99f074bdeb325eec09e324be71f85cdcc1aa173f1abb38bbf9f0214" },
    .{ .key = "hc_t3_r1_hint8_w0_i1", .sha256 = "b39ce6a1ce93baee0163ef95cfb6ce9220d235d18b1de82d2d9d00ac40c1f395" },
    .{ .key = "hc_t3_r1_hint8_w1_i0", .sha256 = "9d644a8540491545972844bd670cbf63f899dc8188f3541f13dfc09921e7638a" },
    .{ .key = "hc_t3_r1_hint8_w1_i1", .sha256 = "7019a049ca011876048e3584a0c13cc360bfe2ee95a8e9b28a76478e26101810" },
    .{ .key = "hc_t3_r1_q8g64_w0_i0", .sha256 = "557d567d7c1391aab5877a45c02bd5c20521f6ac1d2e7ef2c7e72a9b8e2014f2" },
    .{ .key = "hc_t3_r1_q8g64_w0_i1", .sha256 = "9a02c80ec2e3237d2c9b2860ca4707a562e2a210a267b43d02c6ba0e3bb82708" },
    .{ .key = "hc_t3_r1_q8g64_w1_i0", .sha256 = "46a37ef5b23b3130b5df657a2a6ce080f7f3130d408a8e18b522d1678c2e6372" },
    .{ .key = "hc_t3_r1_q8g64_w1_i1", .sha256 = "9cb3c62a0ff6a39fd5960325df6a17c3778f2e788d1d51f3fc56f63ec12a06df" },
    .{ .key = "hc_t4_l1_hint8_m4", .sha256 = "2a8057777afeba605e936fb8773299088f271b2d6be5afb066b8484d8e70b25b" },
    .{ .key = "hc_t4_l1_hint8_m5", .sha256 = "b8d21af6ac173a8dda857a86e9a0215b5fc0deb84edbb30340f8c1e836ca80f5" },
    .{ .key = "hc_t4_l1_q8g64_m2", .sha256 = "accf7659a1bc35ea3ee9aad75b9d4590c907366555f79e9bc2d449fa6cabecd5" },
    .{ .key = "hc_t4_l1_q8g64_m4", .sha256 = "a2a52138ff1211e592963e15838fc23612f820589cfb0fed7b7370e39e73180e" },
    .{ .key = "hc_t4_l2_hint8_m4", .sha256 = "dc387a7b152947349aae9f0d6a024156f17f2b1a4c2d079d4ba51b2cb903c4f4" },
    .{ .key = "hc_t4_l2_hint8_m8", .sha256 = "925108917c6c250c457792959cf09bcdd085147bb962b28338e7e23a19866829" },
    .{ .key = "hc_t4_l2_q8g64_m1", .sha256 = "27edd96e74e215d1f6a997f3e3b1f01fc71e83a5ed266d21e464ad7fcba84313" },
    .{ .key = "hc_t4_l2_q8g64_m4", .sha256 = "65b9178a35679456026817ce011ddd592c28e48f3d05c5c14337645ad4fa7033" },
};

pub fn lookup(key: []const u8) !*const HexDigest {
    for (GOLDEN) |e| {
        if (std.mem.eql(u8, e.key, key)) return e.sha256;
    }
    std.debug.print("[N4-SHA256-MISSING-KEY] unknown fixture key: {s}\n", .{key});
    return error.TestUnexpectedResult;
}

pub fn expectHexKey(key: []const u8, actual: HexDigest) !void {
    const expected = try lookup(key);
    if (!std.mem.eql(u8, &actual, expected)) {
        std.debug.print(
            "[N4-SHA256-MISMATCH] {s}: actual={s} expected={s}\n",
            .{ key, actual, expected.* },
        );
        return error.TestExpectedEqual;
    }
}

pub fn expectSliceKey(comptime T: type, key: []const u8, slice: []const T) !void {
    try expectHexKey(key, hashSlice(T, slice));
}

pub fn expectTensorKey(key: []const u8, t: anytype) !void {
    try expectHexKey(key, hashTensor(t));
}

pub fn expectHexKeyFmt(comptime fmt: []const u8, args: anytype, actual: HexDigest) !void {
    var buf: [128]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, fmt, args);
    try expectHexKey(key, actual);
}

pub fn expectSliceKeyFmt(comptime T: type, comptime fmt: []const u8, args: anytype, slice: []const T) !void {
    try expectHexKeyFmt(fmt, args, hashSlice(T, slice));
}

pub fn expectTensorKeyFmt(comptime fmt: []const u8, args: anytype, t: anytype) !void {
    try expectHexKeyFmt(fmt, args, hashTensor(t));
}
