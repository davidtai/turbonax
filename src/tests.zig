//! TurboNAX's GPU test root (`zig build suite`, build.zig `suiteModule`): the GPU correctness tests, by name, over the
//! module `turbonax` (src/root.zig, the one TurboNAX the kit's module is built over). Each GPU test's name starts
//! `gpu-nax:`; each one needs a NAX GPU and MLX linked, and skips elsewhere. `zig build test` runs the MLX-free tests.
//! A consumer that runs them from its own test binary names the same functions (`turbonax.suite`) in its own tests.

const std = @import("std");
const nax = @import("turbonax");

test "gpu-nax: gemm int8 correct" {
    try nax.suite.correctness(.int8);
}
test "gpu-nax: gemm bf16 correct" {
    try nax.suite.correctness(.bf16);
}

test "gpu-nax: gemmI8Block: HINT8 (B256F) and B / B/R folds (b 32, 64, 128, 256) give the oracle's bits (full and edge tiles, 128x64 sg8, split-K, one row); x rows one late and the next block's scales fail; the refusals" {
    try nax.suite.blockCorrectness();
}
test "gpu-nax: quantizeI8: HINT8 and every benchmark arm's quantizer (H<h> rotation, F) at K 1152, 2304 and 3072 on both sides, bf16 and f32 in, gives the oracle's codes and scales bit for bit; the reference unrotated fails; the refusals" {
    try nax.suite.quantCorrectness();
}
test "gpu-nax: hint8_gemv" {
    try nax.suite.gemvHint8Correctness();
}
test "gpu-nax: hint8_gemv: Wave 31B TNX_H8_GEMV_FAST=5 0-ULP parity and repeat determinism" {
    try nax.hint8_gemv.suiteGemvFast5Parity();
}
test "gpu-nax: rotateHint8 (H=64, 256; M=1, 8, 64; bf16 and f32)" {
    try nax.suite.rotateHint8Correctness();
}
test "gpu-nax: rq reference: the reference HINT8 row quantizer (rq.metal) equals quantizeI8 I8-H256-RF, quantizeActSmallM and the oracle bit for bit" {
    try nax.suite.rqReferenceCorrectness();
}
test "gpu-nax: hint8_nax_narrow: quantizeActSmallM bit-for-bit oracle parity and gemmI8Narrow M=1..64 RF/B256F + Multi3 NAX correctness" {
    try nax.suite.gemmI8NarrowCorrectness();
}

// hint8_decode's tests (w8a8/hint8_decode_test.zig, by name).
test "gpu-nax: hint8_decode: gemvQ4G64PreRotated (M 1 to 16, K 256 to 4096, bf16, f16 and f32) matches MLX's quantized_matmul and the float64 sum; the refusals" {
    try nax.hint8_decode.suite.gemvQ4G64Correctness();
}
test "gpu-nax: hint8_decode: gemvHint8W8a16HwPreRotated (bn64/ks2 and bn32/ks4, M 1 to 16) matches the float64 reference and gemvHint8PreRotated; rows one late fail; the refusals" {
    try nax.hint8_decode.suite.gemvHint8W8a16HwCorrectness();
}
test "gpu-nax: hint8_decode: gemmI8NarrowFused's host oracle matches the float64 product; rows one late fail (MLX-free)" {
    try nax.hint8_decode.suite.checkNarrowFusedHostOracle();
}
test "gpu-nax: hint8_decode: gemmI8NarrowFused (M 1 to 16, RF) gives its host oracle's bits; rows and scales one late fail; the refusals" {
    try nax.hint8_decode.suite.gemmI8NarrowFusedCorrectness();
}

// The Qwen4 modules' parity tests (by name).
test "gpu-nax: hint8_w8a16_b256: M=1..16 B256F hw NAX GEMV parity" {
    try nax.hint8_w8a16_b256.suiteParity();
}
test "gpu-nax: hint8_moe_fused: Stage1 SwiGLU+quant, Stage2 scatter, decode Stage1+Stage2 parity" {
    try nax.hint8_moe_fused.suiteParity();
}
test "gpu-nax: hint4l: unpack, decode GEMV, Stage2 wsum, prefill coop NAX & scatter parity (G16 & G32)" {
    try nax.hint4l.moe.suiteParity();
}
test "gpu-nax: hint4l: RegDirect Stage-1 fused rotQuant256 (MODE 40) 0-ULP parity and repeat determinism" {
    try nax.hint4l.moe.suiteRegDirectS1FuseRqParity();
}
test "gpu-nax: qwen4/hc: fused HC norm+rot+write, inject, and SiLU+up+mix parity" {
    try nax.qwen4.hc.suiteParity();
}
test "gpu-nax: qwen4/hc: Wave 31B B=1 L2_NSG4 + L1_BM2 0-ULP parity and repeat determinism" {
    try nax.qwen4.hc.suiteWave31HcB1Parity();
}
test "gpu-nax: qwen4/hc: hcUpMixPrefillFromHSmallM 1000 adversarial tie sets are bit-equal across all 32 rows" {
    try nax.qwen4.hc.suiteSmallMIdenticalRowTie1000();
}
test "gpu-nax: qwen4/ple: fused gate-norm (modes 1 and 3) repeats byte-identically at 256 and 8192 rows" {
    try nax.qwen4.ple.suiteRepeat();
}
test "gpu-nax: qwen4/ple: fused gate-norm (modes 1 and 3) matches unfused MLX reference within bound" {
    try nax.qwen4.ple.suiteParity();
}
test "gpu-nax: qwen4/epilogue: Wave 28C solo lazy-commit in-place GDN parity" {
    try nax.qwen4.epilogue.suiteWave28SoloLazyParity();
}
test "gpu-nax: qsa: QSA score, select, prefill NAX SDPA, decode split-KV parity" {
    try nax.qsa.suiteParity();
}

// int8_attn's tests (dit/int8_attn.zig, by name).
test "gpu-nax: int8_attn: int8 attention equals sdpa within quantization error (GQA, ragged length)" {
    try nax.int8_attn.suite.testGqaRagged();
}
test "gpu-nax: int8_attn: int8 attention equals sdpa within quantization error (MHA, whole blocks)" {
    try nax.int8_attn.suite.testMhaWholeBlocks();
}
test "gpu-nax: int8_attn: int8 attention equals sdpa within quantization error (fewer queries than keys)" {
    try nax.int8_attn.suite.testFewerQueries();
}
test "gpu-nax: int8_attn: int8 attention reads a v wider than q (a LoRA-adapted v_proj comes out f32) as the same values" {
    try nax.int8_attn.suite.testWideV();
}
test "gpu-nax: int8_attn: int8 attention heads: a batch of f16 rows equals sdpa row for row, in sdpa's layout and dtype" {
    try nax.int8_attn.suite.testHeadsBatch();
}
test "gpu-nax: int8_attn: int8 attention declines where the matrix unit is absent, so a default-on machine without NAX keeps sdpa" {
    try nax.int8_attn.suite.testDeclinesWithoutNax();
}

// int8_attn_f64's tests (dit/int8_attn_f64.zig, by name).
test "gpu-nax: int8_attn_f64: the int8 attention matches float64 over its own Q/K codes and V's per-channel codes, within P's int8 rounding (GQA 4 with a ragged block, MHA over whole blocks); the next kv head and keys shifted by one against the values fail" {
    try nax.int8_attn_f64.suite.testFloat64();
}
