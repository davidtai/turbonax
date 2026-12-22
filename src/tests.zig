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
test "gpu-nax: bmm bf16 correct" {
    try nax.batched_f64.correctness();
}
test "gpu-nax: mpp layout: every launched matmul2d op's destination map on this OS: the used elements are its M x N outputs once each, the capacity fits the kernel's CAP, a second destination type has the same map, the SwiGLU and 16x32x16 fragment hand layouts are MPP's; a duplicated coordinate, a short CAP, a late SwiGLU run and a swapped fragment map fail" {
    try nax.mpp_layout.testLayouts();
}

// The gathers' tests (src/gather/gather.zig, by name).
test "gpu-nax: gather: staged NAX gate/up: DeepSeek-V4.1's one-pass and 8192-row calls take the seg 128 schedule, narrower calls the staged one" {
    try nax.gather.suite.testStagedGateUpSchedule();
}
test "gpu-nax: gather: segmented NAX sorted gather: a failed canary keeps an earlier op's latch and drops its own" {
    try nax.gather.suite.testCanaryLatch();
}
test "gpu-nax: gather: segmented NAX sorted gather planner selects measured shape classes" {
    try nax.gather.suite.testPlanner();
}
test "gpu-nax: gather: segmented NAX sorted gather matches MLX on ragged expert runs" {
    try nax.gather.suite.testRaggedRuns();
}
test "gpu-nax: gather: segmented NAX sorted gather matches stock across Flash Next and quantization shapes" {
    try nax.gather.suite.testMatchesStock();
}
test "gpu-nax: gather: segmented NAX sorted gather matches stock bit for bit on FP4 banks (MXFP4 MiMo shapes, NVFP4 Flash Next shapes)" {
    try nax.gather.suite.testMatchesStockFp4();
}
test "gpu-nax: gather: segmented NAX sorted gather row map and paired SwiGLU match composed projections" {
    try nax.gather.suite.testRowMapAndPaired();
}
test "gpu-nax: gather: segmented NAX sorted gather: a gate/up bank fused along its rows gives the paired kernel's bits" {
    try nax.gather.suite.testFusedGateUpBank();
}
test "gpu-nax: gather: segmented NAX paired SwiGLU with per-expert scales matches the split path (NVFP4 GLM-5.3 Pro and Flash Next shapes, MXFP4)" {
    try nax.gather.suite.testPairedExpertScales();
}
test "gpu-nax: gather: segmented NAX gathers on every fp4 code: all 16 e2m1 codes, every e4m3 / e8m0 scale code (NaNs, subnormals, 2^-127..2^127), NaN rows, the clamp on NaN" {
    try nax.gather.suite.testEveryFp4Code();
}
test "gpu-nax: gather: segmented NAX paired SwiGLU refuses scales it cannot bind" {
    try nax.gather.suite.testPairedRefusesScales();
}
test "gpu-nax: gather: segmented NAX sorted gather: weighted paired SwiGLU matches unweighted times row_wt bit for bit" {
    try nax.gather.suite.testWeightedPaired();
}
test "gpu-nax: gather: staged NAX sorted gather is the seg/db kernels' words at DeepSeek-V4.1's routed experts (NVFP4 and MXFP4, every staged tile, odd prompt rows)" {
    try nax.gather.suite.testStagedMatchesSegDb();
}
test "gpu-nax: gather: staged NAX sorted gather: tiles cut taller than the kernel's tile (a planted plan mismatch) lose rows and differ" {
    try nax.gather.suite.testStagedPlantedMismatch();
}
test "gpu-nax: gather: the sorted and row-mapped gathers match float64 on every format; shifted experts and a late row map fail" {
    try nax.gather_f64.testFloat64Gathers();
}
test "gpu-nax: gather: the paired SwiGLU matches float64 on every format and with NVFP4 per-expert scales; shifted experts and a dropped scale fail" {
    try nax.gather_f64.testFloat64Paired();
}
test "gpu-nax: w8a8 tile matches gemmI8" {
    try nax.suite.w8a8MatchesGemmI8();
}
test "gpu-nax: gemmI8Block: HINT8 (B256F) and B / B/R folds (b 32, 64, 128, 256) give the oracle's bits on layouts C and S (full and edge tiles, 128x64 sg8, split-K, one row); x rows one late and the next block's scales fail; the refusals" {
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
test "gpu-nax: hint8_convert: the retrofit converters (NVFP4, MXFP8 and affine-8 expert banks at h 256 and 64; affine-8 and MXFP8 linears at I8-H<h>-RF and the HINT8 block format) give the retrofit reference's codes and scales bit for bit; a bank against the wrong h fails; the refusals" {
    try nax.suite.convertCorrectness();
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
test "gpu-nax: qwen4/q4_gemv: row-invariant Q4-G64 GEMV 0-ULP parity across M=1..16" {
    try nax.qwen4.q4_gemv.suiteParity();
}
test "gpu-nax: qsa: QSA score, select, prefill NAX SDPA, decode split-KV parity" {
    try nax.qsa.suiteParity();
}

// qmv_nax2's tests (qmm/qmv_nax2.zig, by name).
test "gpu-nax: qmv_nax2: qmv_nax2.formFor: routes 6..16 narrow and declines everything else" {
    try nax.qmv_nax2.suite.testFormFor();
}
test "gpu-nax: qmv_nax2: qmv_nax2: a CPU-stream call declines" {
    try nax.qmv_nax2.suite.testCpuStreamDeclines();
}
test "gpu-nax: qmv_nax2: qmv_nax2: every real Bonsai projection shape routes at verify width" {
    try nax.qmv_nax2.suite.testBonsaiShapesRoute();
}
test "gpu-nax: qmv_nax2: qmv_nax2 narrow: no worse than stock quantized_matmul against f32 truth (M 6..16)" {
    try nax.qmv_nax2.suite.testNarrowVsStock();
}
test "gpu-nax: qmv_nax2: qmv_nax2 narrow: row tiling holds across and past a 16-row block" {
    try nax.qmv_nax2.suite.testNarrowRowTiling();
}
test "gpu-nax: qmv_nax2: qmv_nax2 narrow: the half dequant is bit-identical to the f32 dequant" {
    try nax.qmv_nax2.suite.testHalfDequantBits();
}

// lane_qmm's tests (qmm/lane_qmm.zig, by name).
test "gpu-nax: lane_qmm: lane_qmm: prompt-width calls on a tiled weight leave the plan caches at their lane-width size" {
    try nax.lane_qmm.suite.testPromptWidthPlanCaches();
}
test "gpu-nax: lane_qmm: lane_qmm: every row of an R-row call equals its one-row call bit for bit up to 128 rows, at 4, 5, 6 and 8 bits, tiled in place or not, and the product is the fp32 one" {
    try nax.lane_qmm.suite.testRowsEqualOneRow();
}
test "gpu-nax: lane_qmm: lane_qmm: past 128 rows a weight tiled in place gives MLX's qmm bits at 4, 5, 6 and 8 bits, whole and for every row view" {
    try nax.lane_qmm.suite.testPrefillMlxBits();
}
test "gpu-nax: lane_qmm: lane_qmm: int8 prefill on a tiled weight is the int8 activation's fp32 product at 4, 6 and 8 bits and both column tiles, whole and for every row view; 5 bits keeps the fp prefill's bits" {
    try nax.lane_qmm.suite.testInt8Prefill();
}
test "gpu-nax: lane_qmm: lane_qmm: releasing one model's tiled weights keeps another's" {
    try nax.lane_qmm.suite.testReleaseKeepsOthers();
}

// qmm_int8's tests (qmm/qmm_int8.zig, by name).
test "gpu-nax: qmm_int8: qmm_int8: error stays within a small multiple of stock at prompt width" {
    try nax.qmm_int8.suite.testErrorVsStock();
}
test "gpu-nax: qmm_int8: qmm_int8: a failing kernel test leaves no latch for the next test" {
    try nax.qmm_int8.suite.testNoLatchLeft();
}
test "gpu-nax: qmm_int8: qmm_int8: a width that is not a whole tile keeps the bar (GDN b/a projections)" {
    try nax.qmm_int8.suite.testWidthEdge();
}
test "gpu-nax: qmm_int8: qmm_int8: a row count that is not a whole tile keeps the bar" {
    try nax.qmm_int8.suite.testRowsEdge();
}
test "gpu-nax: qmm_int8: qmm_int8: sibling projections of one activation quantize it once" {
    try nax.qmm_int8.suite.testQuantizeOnce();
}
test "gpu-nax: qmm_int8: qmm_int8: a CPU-stream call declines" {
    try nax.qmm_int8.suite.testCpuStreamDeclines();
}
test "gpu-nax: qmm_int8: qmm_int8: declines below its row floor" {
    try nax.qmm_int8.suite.testRowFloor();
}
test "gpu-nax: qmm_int8: qmm_int8: the fused rotation equals rotating first, bit for bit" {
    try nax.qmm_int8.suite.testFusedRotationBits();
}
test "gpu-nax: qmm_int8: qmm_int8: a fresh cache derives its own constants for a reused weight handle" {
    try nax.qmm_int8.suite.testFreshCacheConstants();
}

// lane_attn's tests (attention/lane_attn.zig, by name).
test "gpu-nax: lane_attn: lane_attn: every window row equals the one-row step at its position, and matches MLX's sdpa" {
    try nax.lane_attn.suite.testWindowRowsEqualOneRow();
}
test "gpu-nax: lane_attn: lane_attn: a tree node equals the one-row step over its own path's keys" {
    try nax.lane_attn.suite.testTreeNodeEqualsPath();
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

// nax_attention's tests (attention/nax_attention.zig, by name).
test "gpu-nax: nax_attention: nax attention q/k 192 (MiMo) or 128 (Flint), v 128: causal, windowed and sunk prefill track fp32 attention" {
    try nax.nax_attention.suite.testTracksFp32();
}
test "gpu-nax: nax_attention: nax attention 192/128: key-range passes reproduce one dispatch bit for bit" {
    try nax.nax_attention.suite.testPassesBits();
}
test "gpu-nax: nax_attention: nax attention: a long causal prefill splits into ~8k-key passes, a window never does" {
    try nax.nax_attention.suite.testPassSplit();
}
test "gpu-nax: nax_attention: nax attention 256 int8 QK: causal prefill tracks fp32 attention, tails and offset keys included" {
    try nax.nax_attention.suite.testInt8QkTracksFp32();
}
test "gpu-nax: nax_attention: nax attention 256 int8 QK: verify widths decline" {
    try nax.nax_attention.suite.testInt8QkVerifyDeclines();
}
test "gpu-nax: nax_attention: int8 Q/K quantizers: codes and scales of both attention kernels are pinned bit for bit" {
    try nax.nax_attention.suite.testQuantizersPinned();
}

// qkv_mpp's tests (attention/qkv_mpp.zig, by name).
test "gpu-nax: qkv_mpp: the packed-KV matmul2d attention matches float64 at kv8 and kv4 (t_q 1, 4, 8; 2 to 11 splits; a short cache); the next head, a dropped page and no causal limit fail" {
    try nax.qkv_mpp.suite.testFloat64();
}

// decoded_gather's tests (decoded_gather/decoded_gather.zig, by name).
test "gpu-nax: decoded_gather: the NAX gathered GEMM over a row decoder and its fused gate+up (with and without the clip) match float64 on ragged expert runs; shifted experts, late rows and a dropped clip fail" {
    try nax.decoded_gather.suite.testFloat64();
}

// lane_qmm_f64's tests (qmm/lane_qmm_f64.zig, by name).
test "gpu-nax: lane_qmm_f64: the lane GEMM matches float64 at 4, 5, 6 and 8 bits (1, 5, 33, 128 rows; COOP and NARROW; tiled in place, lane and PREFILL calls); the next column, a late row and a dropped group fail" {
    try nax.lane_qmm_f64.suite.testFloat64();
}

// vqmm_nax_f64's tests (linear/vqmm_nax_f64.zig, by name).
test "gpu-nax: vqmm_nax_f64: the NAX m16 verify tile matches float64 at 4, 5, 6 and 8 bits (groups 32, 64, 128); the next column, a late row and a dropped K-chunk partial fail" {
    try nax.vqmm_nax_f64.suite.testFloat64();
}

// mlx_gemm_f64's tests (mlx_gemm/mlx_gemm_f64.zig, by name).
test "gpu-nax: mlx_gemm_f64: MLX's fused NAX GEMM matches float64 at deepseek_v41's router (f32 and bf16 MMA, single and blocked sums) and wo_a group shapes; the next column, a late row and a dropped K block fail" {
    try nax.mlx_gemm_f64.suite.testFloat64();
}

// narrow_f64's tests (narrow/narrow_f64.zig, by name).
test "gpu-nax: narrow_f64: the 32-column GEMM matches float64 at K 5,120 and 1,024 (f32 and bf16 out, a partial row tile); the next head, a late row and a dropped K step fail" {
    try nax.narrow_f64.suite.testFloat64();
}

// lane_attn_f64's tests (attention/lane_attn_f64.zig, by name).
test "gpu-nax: lane_attn_f64: the lane decode attention matches float64 on chains (600 keys through strided views, 24 keys) and a tree (150 and 10 committed keys); the next kv head, a row without its newest key and a node without its own row fail" {
    try nax.lane_attn_f64.suite.testFloat64();
}

// nax_attention_f64's tests (attention/nax_attention_f64.zig, by name).
test "gpu-nax: nax_attention_f64: the NAX prefill attention matches float64 at 192/128 and 128/128 (causal with a cached prefix, a band of 8 with sinks, a band of 128 with sinks at GQA 4); the next kv head, a band one key wider and dropped sinks fail" {
    try nax.nax_attention_f64.suite.testFloat64();
}

// int8_attn_f64's tests (dit/int8_attn_f64.zig, by name).
test "gpu-nax: int8_attn_f64: the int8 attention matches float64 over its own Q/K codes and V's per-channel codes, within P's int8 rounding (GQA 4 with a ragged block, MHA over whole blocks); the next kv head and keys shifted by one against the values fail" {
    try nax.int8_attn_f64.suite.testFloat64();
}

// gather_fp4_f64's tests (gather/reference_fp4.zig, by name).
test "gpu-nax: gather_fp4_f64: the routed gate+up (seg/db and staged) and the row-mapped gather match float64 at DeepSeek-V4.1's served shapes in NVFP4 (per-expert scales) and MXFP4; shifted experts, the next pair's weight and a late row map fail" {
    try nax.gather_fp4_f64.suite.testServedGateUp();
}
test "gpu-nax: gather_fp4_f64: the down (seg/db, staged, PF_DOWN_BK32 tile) and the down scattered to token order match float64 at DeepSeek-V4.1's served shapes in NVFP4 and MXFP4; shifted experts and the sorted-order read of a scatter fail" {
    try nax.gather_fp4_f64.suite.testServedDown();
}
test "gpu-nax: gather_fp4_f64: the weighted paired SwiGLU (two banks and a fused bank, limit 0 and 1) matches float64 in NVFP4 and MXFP4; shifted experts and the next row's weight fail" {
    try nax.gather_fp4_f64.suite.testWeightedPaired();
}
