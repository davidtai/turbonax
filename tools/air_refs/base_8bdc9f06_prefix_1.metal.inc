// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED TurboNAX v2 Metal 4.0 fused kernel unit.
#define TNX_SUPPORTED_INTER 512
#define TNX_SUPPORTED_K_OUT 2048
#define TNX_SUPPORTED_EXPERTS 256
#define TNX_SUPPORTED_TOPK 8
#define TNX_ROUTE_HYBRID_MAX_PAIRS 8192
#define TNX_ROUTE_HYBRID_T_HOT 4
#define TNX_ROUTE_HYBRID_SMEM_BYTES 16384u
#define TNX_PREFILL_ROUTER_TOPK 8
#define TNX_PREFILL_ROUTER_FG 256
#define TNX_ROUTE_B256_BM 64
#define TNX_ROUTE_B256_NTG 16
#define TNX_ROUTE_PAR_TILE_BM 32
#define TNX_ROUTE_PAR_HOT_MIN_M 17
#define TNX_DET5_HT_SIZE 524288u
#define TNX_DET5_MAX_OVF 262144u
#define TNX_DET5_BLOOM_WORDS 4096u
#define TNX_DET5_MAX_PROBE 128u
#define TNX_DET5_HASH_MUL 2654435761u
#define TNX_DET5_K_OUT 2048u
#define TNX_DET5_VEC_W 8u
#define TNX_QSA_IDX_HEADS 4
#define TNX_QSA_IDX_DIM 128
#define TNX_QSA_HEAD_DIM 256
#define TNX_QSA_GQA_SERVED 8
#define TNX_QSA_RATIO_SERVED 4
#define TNX_QSA_DECODE_CH 32
#define TNX_QSA_DECODE_NS_64 64
#define TNX_QSA_DECODE_NS_65 65
#define TNX_QSA_PREFILL_TOPK_CAP 512
#define TNX_QSA_PREFILL_CAP_R 514
#define TNX_COOP_S1_BM 64
#define TNX_COOP_S1_BN 64
#define TNX_COOP_S1_NSG 8
#define TNX_COOP_S1_FG 256
#define TNX_COOP_S1_BK 128
#define TNX_COOP_S2_BM_IN 64
#define TNX_COOP_S2_BN 128
#define TNX_COOP_S2_NSG 8
#define TNX_COOP_S2_OT_ROWS 32
#define TNX_COOP_S2_FG 256
#define TNX_COOP_S2_MAX_OVF 262144
#define TNX_GDN_HK 16
#define TNX_GDN_HV 32
#define TNX_GDN_DK 128
#define TNX_GDN_DV 128
#define TNX_GDN_CONV_DIM 8192
#define TNX_GDN_CONV_TAPS 4
#define TNX_GDN_CONV_STATE_ROWS 3
#define TNX_GDN_CHUNK_BT 64
#define TNX_GDN_DV_SPLIT 8
#define TNX_GDN_SERIAL_NSG 4
#define TNX_GDN_QKV_STRIDE 12288
#define TNX_GDN_QKV_OFF 0
#define TNX_GDN_Z_OFF 8192
#define TNX_GDN_Z_STRIDE 12288
#define TNX_GDN_AB_STRIDE 64
#define TNX_GDN_A_OFF 0
#define TNX_GDN_B_OFF 32
#define TNX_GDN_EPS_BITS 897988541u
#define TNX_GDN_ROT_K 2048
#define TNX_GDN_FWHT_BLOCK 256
#define TNX_GDN_ROT_SMEM_BYTES 5120u
#define TNX_GDN_WY_PREP_SMEM_BYTES 16384u
#define TNX_GDN_WY_SO_SMEM_BYTES 8192u
#define TNX_HC_COUNT 4
#define TNX_HC_HIDDEN 2048
#define TNX_HC_N_DOWN 256
#define TNX_HC_EPS_BITS 897988541u
#define TNX_H4_DECODE_S1_K 2048
#define TNX_H4_DECODE_S1_N 1024
#define TNX_H4_DECODE_S1_TOPK 8
#define TNX_H4_DECODE_S1_FAST_ROWS_SG 2
#define TNX_H4_DECODE_S1_SGS 2
#define TNX_H4_DECODE_S2_K_OUT 2048
#define TNX_H4_DECODE_S2_INTER 512
#define TNX_H4_DECODE_S2_TOPK 8
#define TNX_H4_DECODE_S2_SMEM_BYTES 1536u
// SPDX-License-Identifier: Apache-2.0
// Quicksilver Portable C++14 Kernel Header (Metal MSL 3.2/4.0, CUDA NVRTC/Clang/NVPTX, AMD HIP Wave32/Wave64).
//
// Default kernel authoring and #223 fusion hook/loader header for Kernel Groups (#221).
// Metal, Clang CUDA, NVPTX, and AMD HIP (Wave32 & Wave64) compile unconditionally in CI;
// NVRTC compiles when `NVRTC_LIB` is present and reports `unverified` otherwise.
// Strictly C++14-compatible (zero RTTI, exceptions, virtuals, function pointers, or C++17 `if constexpr`).
//
// Precise-mode denormal contract:
//   - Bitwise conversions (`qs_bf16_to_f32`, `qs_f32_to_bf16_rne`, `qs_f16_to_f32`): exact IEEE-754
//     subnormal and NaN-payload preservation on ALL backends (Metal, CUDA, AMD HIP).
//   - FP32 ALU arithmetic (`+`, `*`, `/`, `sqrt`) on subnormals:
//       * CUDA (`--ftz=false`, `-fdenormal-fp-math=ieee`) & AMD HIP (`-fdenormal-fp-math=ieee`):
//         exact IEEE-754 FP32 subnormal arithmetic (no FTZ/DAZ).
//       * Apple Silicon Metal (`MTLMathModeSafe`): declared hardware FTZ/DAZ on FP32 ALU ops
//         (Metal Shading Language Spec §7.4: FP32 subnormal inputs and normal->subnormal underflows
//         flush to zero on Apple GPU FP32 ALUs even in `MTLMathModeSafe`; normal FP32/BF16 values
//         `|x| >= 2^-126` (`0x0080`) and `0.0` are IEEE-754 exact).
#ifndef QS_KERNEL_H
#define QS_KERNEL_H

#if defined(QS_FAST_MATH) && defined(QS_REQUIRE_PRECISE)
#error "QS_FAST_MATH is forbidden when QS_REQUIRE_PRECISE is set"
#endif

// Enforce precise FP semantics by default unless a fast-mode kernel explicitly defines QS_FAST_MATH.
// Per-group Safe-with-contraction policy (matching Stock MLX `MTLMathModeSafe`) injects
// `-DQS_FP_CONTRACT_ON=1` strictly from the host compile policy (`KernelBundle.math_mode = .mlx_safe`)
// and the AOT manifest (`backends.tsv` `mlx_safe`), keeping strict division and transcendentals.
// Kernel sources must never `#define QS_FP_CONTRACT_ON`.
#if !defined(QS_FAST_MATH) && !defined(QS_FP_CONTRACT_ON)
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__) && !defined(__METAL_VERSION__)
#pragma clang fp contract(off)
#endif
#endif

// Fixed 32-lane logical sub-group for wave-width-independent precise reductions (Wave32 == Wave64).
#define QS_PRECISE_SUBGROUP_SIZE 32u
#define QS_MAX_WARPS_PER_BLOCK   32u

#define QS_STATIC_ASSERT(cond, msg) static_assert((cond), msg)

// Portable compile-time offsetof macro.
// GCC, Clang, Metal, and Clang CUDA/HIP provide __builtin_offsetof.
// NVIDIA NVRTC (__CUDACC_RTC__, freestanding EDG frontend without <cstddef>) does not
// define __builtin_offsetof; EDG's built-in __INTADDR__ evaluates member offsets as
// C++14 constant expressions valid inside QS_STATIC_ASSERT.
#if defined(__CUDACC_RTC__)
#define QS_OFFSETOF(T, member) ((unsigned long long)__INTADDR__(&(((const T*)0)->member)))
#else
#define QS_OFFSETOF(T, member) __builtin_offsetof(T, member)
#endif

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#include <metal_math>
using namespace metal;

typedef unsigned char      qs_u8;
typedef signed char        qs_i8;
typedef unsigned short     qs_u16;
typedef short              qs_i16;
typedef uint               qs_u32;
typedef int                qs_i32;
typedef unsigned long      qs_u64;
typedef long               qs_i64;
typedef atomic_uint        qs_atomic_u32;

#define QS_DEVICE          inline
#define QS_FORCEINLINE     __attribute__((always_inline))
#define QS_UNUSED          __attribute__((unused))
#define QS_FUNC            static inline QS_UNUSED
#define QS_STATIC_CONSTEXPR static constexpr constant
#define QS_KERNEL          extern "C" kernel void
#define QS_GLOBAL_PTR(T)       device T*
#define QS_GLOBAL_CONST_PTR(T) const device T*
#define QS_CONST_PTR(T)        constant const T*
#define QS_CONST_REF(T)        const T
#define QS_PARAM_REF(T)        constant const T&
#define QS_SHARED_PTR(T)       threadgroup T*
#define QS_SHARED(T, name, N)  threadgroup T name[N]
#define QS_BUF_ATTR(idx)          [[buffer(idx)]]
#define QS_BUF_IN(T, name, slot)  const device T* name [[buffer(slot)]]
#define QS_BUF_OUT(T, name, slot) device T* name [[buffer(slot)]]
#define QS_BUF_CONST(T, name, slot)  constant const T* name [[buffer(slot)]]
#define QS_BUF_SHARED(T, name, slot) threadgroup T* name [[threadgroup(slot)]]
#define QS_PARAM(T, name, slot)   constant T& name [[buffer(slot)]]
#define QS_METAL_ATTRS \
    , uint3 qs_tgid3  [[threadgroup_position_in_grid]] \
    , uint3 qs_tid3   [[thread_position_in_threadgroup]] \
    , uint  qs_tflat  [[thread_index_in_threadgroup]] \
    , uint3 qs_lsize3 [[threads_per_threadgroup]] \
    , uint  qs_lane   [[thread_index_in_simdgroup]] \
    , uint  qs_sgi    [[simdgroup_index_in_threadgroup]]
#define QS_METAL_PASS_ATTRS , qs_tgid3, qs_tid3, qs_tflat, qs_lsize3, qs_lane, qs_sgi
// Minimal Metal system attributes for MatmulCore and minimal-attribute MapCore kernels
// (avoids reserving unused tid3/tflat/lsize3 registers in the AGX backend, keeping register
// pressure and binary size minimal).
#define QS_METAL_MIN_ATTRS \
    , uint3 qs_tgid3  [[threadgroup_position_in_grid]] \
    , uint  qs_lane   [[thread_index_in_simdgroup]] \
    , uint  qs_sgi    [[simdgroup_index_in_threadgroup]]
#define QS_METAL_MIN_PASS_ATTRS , qs_tgid3, qs_lane, qs_sgi
// Minimal Metal system attributes with 16-bit lane/simdgroup indices matching Apple AGX
// hardware registers (avoids 32-bit GPR widening and 16-bit mask overhead on NAX kernels).
#define QS_METAL_MIN_U16_ATTRS \
    , uint3 qs_tgid3  [[threadgroup_position_in_grid]] \
    , ushort qs_lane  [[thread_index_in_simdgroup]] \
    , ushort qs_sgi   [[simdgroup_index_in_threadgroup]]
#define QS_METAL_MIN_U16_PASS_ATTRS , qs_tgid3, qs_lane, qs_sgi
// Minimal Metal system attributes plus hardware flat thread index in threadgroup
// (for TG-memory-heavy MapCore kernels where hardware sr_tidx avoids sgi*32+lane
// overhead without reserving unused tid3/lsize3 registers).
#define QS_METAL_MIN_TIDX_ATTRS \
    , uint3 qs_tgid3  [[threadgroup_position_in_grid]] \
    , uint  qs_tflat  [[thread_index_in_threadgroup]] \
    , uint  qs_lane   [[thread_index_in_simdgroup]] \
    , uint  qs_sgi    [[simdgroup_index_in_threadgroup]]
#define QS_METAL_MIN_TIDX_PASS_ATTRS , qs_tgid3, qs_tflat, qs_lane, qs_sgi
// Exact-attribute Metal parameter macros for verbatim-AIR portable kernels (empty on CUDA/HIP).
#define QS_METAL_GRID1_ATTRS \
    , uint qs_gid1 [[thread_position_in_grid]]
#define QS_METAL_GRID1_PASS_ATTRS , qs_gid1
#define QS_METAL_GRID2_ATTRS \
    , uint2 qs_gid2 [[thread_position_in_grid]]
#define QS_METAL_GRID2_PASS_ATTRS , qs_gid2
#define QS_METAL_GRID3_ATTRS \
    , uint3 qs_gid3 [[thread_position_in_grid]]
#define QS_METAL_GRID3_PASS_ATTRS , qs_gid3
#define QS_METAL_TG1_TID_ATTRS \
    , uint qs_tg1 [[threadgroup_position_in_grid]] \
    , uint qs_tflat [[thread_index_in_threadgroup]]
#define QS_METAL_TG1_TID_PASS_ATTRS , qs_tg1, qs_tflat
#define QS_METAL_TG1_TID_LANE_SG_ATTRS \
    , uint qs_tg1 [[threadgroup_position_in_grid]] \
    , uint qs_tflat [[thread_index_in_threadgroup]] \
    , uint qs_lane [[thread_index_in_simdgroup]] \
    , uint qs_sgi [[simdgroup_index_in_threadgroup]]
#define QS_METAL_TG1_LANE_ATTRS \
    , uint qs_tg1 [[threadgroup_position_in_grid]] \
    , uint qs_lane [[thread_index_in_simdgroup]]
#define QS_METAL_TG2_LANE_ATTRS \
    , uint2 qs_tg2 [[threadgroup_position_in_grid]] \
    , uint qs_lane [[thread_index_in_simdgroup]]
#define QS_METAL_TG2_LANE_PASS_ATTRS , qs_tg2, qs_lane
#define QS_METAL_TG2_LANE_SG_ATTRS \
    , uint2 qs_tg2 [[threadgroup_position_in_grid]] \
    , uint qs_sgi [[simdgroup_index_in_threadgroup]] \
    , uint qs_lane [[thread_index_in_simdgroup]]
#define QS_METAL_TG2_LANE_SG_PASS_ATTRS , qs_tg2, qs_sgi, qs_lane
#define QS_METAL_TG3_LANE_ATTRS \
    , uint3 qs_tg3 [[threadgroup_position_in_grid]] \
    , uint qs_lane [[thread_index_in_simdgroup]]
#define QS_METAL_TG3_LANE_PASS_ATTRS , qs_tg3, qs_lane

#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      (qs_tgid3.x)
#define QS_BLOCK_IDX_Y()      (qs_tgid3.y)
#define QS_BLOCK_IDX_Z()      (qs_tgid3.z)
#define QS_THREAD_IDX_X()     (qs_tid3.x)
#define QS_THREAD_IDX_Y()     (qs_tid3.y)
#define QS_THREAD_IDX_FLAT()  (qs_tflat)
#define QS_BLOCK_DIM_X()      (qs_lsize3.x)
#define QS_BLOCK_DIM_Y()      (qs_lsize3.y)
#define QS_HW_LANE_ID()       (qs_lane)
#define QS_HW_WARP_ID()       (qs_sgi)
#define QS_GRID1_X()          (qs_gid1)
#define QS_GRID2_X()          (qs_gid2.x)
#define QS_GRID2_Y()          (qs_gid2.y)
#define QS_GRID3_X()          (qs_gid3.x)
#define QS_GRID3_Y()          (qs_gid3.y)
#define QS_GRID3_Z()          (qs_gid3.z)
#define QS_TG1_IDX()          (qs_tg1)
#define QS_TG2_X()            (qs_tg2.x)
#define QS_TG2_Y()            (qs_tg2.y)
#define QS_TG3_X()            (qs_tg3.x)
#define QS_TG3_Y()            (qs_tg3.y)
#define QS_TG3_Z()            (qs_tg3.z)

// Explicit memory fence & barrier scopes (true device-scope fence + workgroup barrier everywhere).
#define QS_FENCE_TG()    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup)
#define QS_FENCE_DEV()   atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
#define QS_BARRIER_TG()  threadgroup_barrier(mem_flags::mem_threadgroup)
#define QS_SIMD_BARRIER_TG() simdgroup_barrier(mem_flags::mem_threadgroup)
#define QS_BARRIER_DEV() do { \
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
} while (0)

#define QS_SHFL_XOR_F32(v, mask)   simd_shuffle_xor((v), (ushort)(mask))
#define QS_SHFL_DOWN_F32(v, delta) simd_shuffle_down((v), (ushort)(delta))
#define QS_SHFL_IDX_F32(v, lane)   simd_shuffle((v), (ushort)(lane))
#define QS_SHFL_XOR_U32(v, mask)   simd_shuffle_xor((v), (ushort)(mask))
#define QS_SHFL_DOWN_U32(v, delta) simd_shuffle_down((v), (ushort)(delta))
#define QS_SHFL_IDX_U32(v, lane)   simd_shuffle((v), (ushort)(lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_to_bits(float x) { return as_type<qs_u32>(x); }
QS_FUNC QS_FORCEINLINE float  qs_bits_to_f32(qs_u32 b) { return as_type<float>(b); }
QS_FUNC QS_FORCEINLINE float  qs_fabs(float x) { return metal::fabs(x); }
QS_FUNC QS_FORCEINLINE float  qs_fmax(float a, float b) { return metal::fmax(a, b); }
QS_FUNC QS_FORCEINLINE float  qs_rint_rne(float x) { return metal::rint(x); }
QS_FUNC QS_FORCEINLINE float  qs_fma(float a, float b, float c) { return metal::fma(a, b, c); }
// Exact 1.0f / precise::sqrt(x) on Metal and non-Metal.
QS_FUNC QS_FORCEINLINE float  qs_sqrt_precise_f32(float x) { return metal::precise::sqrt(x); }
QS_FUNC QS_FORCEINLINE float  qs_rsqrt_precise(float x) { return 1.0f / metal::precise::sqrt(x); }
// Hardware precise reciprocal sqrt: metal::precise::rsqrt(x) on Metal (may differ by <=1 ULP from 1/sqrt(x)); falls back to 1.0f / sqrt(x) elsewhere.
QS_FUNC QS_FORCEINLINE float  qs_hw_precise_rsqrt_f32(float x) { return metal::precise::rsqrt(x); }
// Metal transcendentals: unsuffixed `qs_<op>_f32` (`metal::{rsqrt,exp,log,exp2,tanh,cos,sin}`)
// follow the unit's compile math mode; `qs_<op>_precise_f32` pins `metal::precise::<op>`;
// `qs_fast_<op>_f32` pins `metal::fast::<op>`. Non-Metal freestanding deletes transcendentals.
QS_FUNC QS_FORCEINLINE float  qs_rsqrt_f32(float x) { return metal::rsqrt(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp_f32(float x) { return metal::exp(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp_precise_f32(float x) { return metal::precise::exp(x); }
QS_FUNC QS_FORCEINLINE float  qs_log_f32(float x) { return metal::log(x); }
QS_FUNC QS_FORCEINLINE float  qs_log_precise_f32(float x) { return metal::precise::log(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp2_f32(float x) { return metal::exp2(x); }
QS_FUNC QS_FORCEINLINE float  qs_fast_exp_f32(float x) { return metal::fast::exp(x); }
QS_FUNC QS_FORCEINLINE float  qs_fast_exp2_f32(float x) { return metal::fast::exp2(x); }
QS_FUNC QS_FORCEINLINE float  qs_tanh_f32(float x) { return metal::tanh(x); }
QS_FUNC QS_FORCEINLINE float  qs_tanh_precise_f32(float x) { return metal::precise::tanh(x); }
QS_FUNC QS_FORCEINLINE float  qs_clamp_f32(float x, float lo, float hi) { return metal::clamp(x, lo, hi); }
QS_FUNC QS_FORCEINLINE float  qs_max_f32(float a, float b) { return metal::max(a, b); }
QS_FUNC QS_FORCEINLINE float  qs_min_f32(float a, float b) { return metal::min(a, b); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_min_u32(qs_u32 a, qs_u32 b) { return metal::min(a, b); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_max_u32(qs_u32 a, qs_u32 b) { return metal::max(a, b); }
QS_FUNC QS_FORCEINLINE float  qs_cos_f32(float x) { return metal::cos(x); }
QS_FUNC QS_FORCEINLINE float  qs_sin_f32(float x) { return metal::sin(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp2_precise_f32(float x) { return metal::precise::exp2(x); }
QS_FUNC QS_FORCEINLINE float  qs_log2_precise_f32(float x) { return metal::precise::log2(x); }
QS_FUNC QS_FORCEINLINE float  qs_cos_precise_f32(float x) { return metal::precise::cos(x); }
QS_FUNC QS_FORCEINLINE float  qs_sin_precise_f32(float x) { return metal::precise::sin(x); }
// Explicit-policy non-MLX f32 activations (distinct from `qs_{sigmoid,silu}_mlx_*`, #922 Ruling 2).
QS_FUNC QS_FORCEINLINE float  qs_sigmoid_precise_f32(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
QS_FUNC QS_FORCEINLINE float  qs_silu_precise_f32(float x) { return x / (1.0f + metal::precise::exp(-x)); }
QS_FUNC QS_FORCEINLINE float  qs_softplus_thresh20_precise_f32(float x) { return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x)); }
QS_FUNC QS_FORCEINLINE float  qs_simd_sum_fast(float v) { return metal::simd_sum(v); }
QS_FUNC QS_FORCEINLINE float  qs_simd_max_fast(float v) { return metal::simd_max(v); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd_min_u32_fast(qs_u32 v) { return metal::simd_min(v); }

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(addr), val, memory_order_relaxed);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(addr), val, memory_order_relaxed);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(addr), val, memory_order_relaxed);
}

#else // CUDA (NVRTC / Clang CUDA / freestanding NVPTX) or AMD HIP (Wave32 / Wave64)

typedef unsigned char      qs_u8;
typedef signed char        qs_i8;
typedef unsigned short     qs_u16;
typedef short              qs_i16;
typedef unsigned int       qs_u32;
typedef int                qs_i32;
typedef unsigned long long qs_u64;
typedef long long          qs_i64;
typedef qs_u32             qs_atomic_u32;

#define QS_FORCEINLINE         __attribute__((always_inline))
#if defined(__clang__) || defined(__GNUC__)
#define QS_UNUSED              __attribute__((unused))
#else
#define QS_UNUSED
#endif
#define QS_STATIC_CONSTEXPR    static constexpr
#define QS_METAL_ATTRS
#define QS_METAL_PASS_ATTRS
#define QS_METAL_MIN_ATTRS
#define QS_METAL_MIN_PASS_ATTRS
#define QS_METAL_MIN_U16_ATTRS
#define QS_METAL_MIN_U16_PASS_ATTRS
#define QS_METAL_MIN_TIDX_ATTRS
#define QS_METAL_MIN_TIDX_PASS_ATTRS
#define QS_METAL_GRID1_ATTRS
#define QS_METAL_GRID1_PASS_ATTRS
#define QS_METAL_GRID2_ATTRS
#define QS_METAL_GRID2_PASS_ATTRS
#define QS_METAL_GRID3_ATTRS
#define QS_METAL_GRID3_PASS_ATTRS
#define QS_METAL_TG1_TID_ATTRS
#define QS_METAL_TG1_TID_PASS_ATTRS
#define QS_METAL_TG1_TID_LANE_SG_ATTRS
#define QS_METAL_TG1_LANE_ATTRS
#define QS_METAL_TG2_LANE_ATTRS
#define QS_METAL_TG2_LANE_PASS_ATTRS
#define QS_METAL_TG2_LANE_SG_ATTRS
#define QS_METAL_TG2_LANE_SG_PASS_ATTRS
#define QS_METAL_TG3_LANE_ATTRS
#define QS_METAL_TG3_LANE_PASS_ATTRS
#define QS_GRID1_X()          (QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_GRID2_X()          (QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_GRID2_Y()          (QS_BLOCK_IDX_Y() * QS_BLOCK_DIM_Y() + QS_THREAD_IDX_Y())
#define QS_GRID3_X()          (QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_GRID3_Y()          (QS_BLOCK_IDX_Y() * QS_BLOCK_DIM_Y() + QS_THREAD_IDX_Y())
#define QS_GRID3_Z()          (QS_BLOCK_IDX_Z() * QS_BLOCK_DIM_Z() + QS_THREAD_IDX_Z())
#define QS_TG1_IDX()          (QS_BLOCK_IDX_X())
#define QS_TG2_X()            (QS_BLOCK_IDX_X())
#define QS_TG2_Y()            (QS_BLOCK_IDX_Y())
#define QS_TG3_X()            (QS_BLOCK_IDX_X())
#define QS_TG3_Y()            (QS_BLOCK_IDX_Y())
#define QS_TG3_Z()            (QS_BLOCK_IDX_Z())
#define QS_GLOBAL_PTR(T)       T*
#define QS_GLOBAL_CONST_PTR(T) const T*
#define QS_CONST_PTR(T)        const T*
#define QS_CONST_REF(T)        const T&
#define QS_PARAM_REF(T)        const T&
#define QS_BUF_ATTR(idx)
#define QS_BUF_IN(T, name, slot)  const T* name
#define QS_BUF_OUT(T, name, slot) T* name
#define QS_BUF_CONST(T, name, slot)  const T* name
#define QS_BUF_SHARED(T, name, slot) T* name
#define QS_PARAM(T, name, slot)   T name

#if defined(__CUDACC_RTC__)
#define QS_DEVICE             __device__ inline
#define QS_FUNC               __device__ static inline
#define QS_EXTERN_DEVICE      extern "C" __device__
#define QS_KERNEL             extern "C" __global__ void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) __shared__ T name[N]
#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      ((qs_u32)blockIdx.x)
#define QS_BLOCK_IDX_Y()      ((qs_u32)blockIdx.y)
#define QS_BLOCK_IDX_Z()      ((qs_u32)blockIdx.z)
#define QS_THREAD_IDX_X()     ((qs_u32)threadIdx.x)
#define QS_THREAD_IDX_Y()     ((qs_u32)threadIdx.y)
#define QS_THREAD_IDX_Z()     ((qs_u32)threadIdx.z)
#define QS_BLOCK_DIM_X()      ((qs_u32)blockDim.x)
#define QS_BLOCK_DIM_Y()      ((qs_u32)blockDim.y)
#define QS_BLOCK_DIM_Z()      ((qs_u32)blockDim.z)
#define QS_THREAD_IDX_FLAT()  (QS_THREAD_IDX_Y() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_HW_LANE_ID()       (QS_THREAD_IDX_FLAT() & 31u)
#define QS_HW_WARP_ID()       (QS_THREAD_IDX_FLAT() >> 5u)

#define QS_FENCE_TG()         __threadfence_block()
#define QS_FENCE_DEV()        __threadfence()
#define QS_BARRIER_TG()       __syncthreads()
#define QS_BARRIER_DEV()      do { __threadfence(); __syncthreads(); } while (0)

#define QS_SHFL_XOR_F32(v, mask)   __shfl_xor_sync(0xffffffffu, (v), (mask))
#define QS_SHFL_DOWN_F32(v, delta) __shfl_down_sync(0xffffffffu, (v), (delta))
#define QS_SHFL_IDX_F32(v, lane)   __shfl_sync(0xffffffffu, (v), (lane))
#define QS_SHFL_XOR_U32(v, mask)   __shfl_xor_sync(0xffffffffu, (v), (mask))
#define QS_SHFL_DOWN_U32(v, delta) __shfl_down_sync(0xffffffffu, (v), (delta))
#define QS_SHFL_IDX_U32(v, lane)   __shfl_sync(0xffffffffu, (v), (lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) { return atomicAdd(addr, val); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) { return atomicOr(addr, val); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) { return atomicMax(addr, val); }

#elif defined(__NVPTX__)
#if defined(__CUDA__)
#define QS_DEVICE             __attribute__((device)) inline
#define QS_FUNC               __attribute__((device)) static inline QS_UNUSED
#define QS_EXTERN_DEVICE      extern "C" __attribute__((device))
#define QS_KERNEL             extern "C" __attribute__((global)) void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) __attribute__((shared)) T name[N]
#else
#define QS_DEVICE             inline
#define QS_FUNC               static inline QS_UNUSED
#define QS_EXTERN_DEVICE      extern "C"
#define QS_KERNEL             extern "C" __attribute__((nvptx_kernel)) void
#define QS_SHARED_PTR(T)      __attribute__((address_space(3))) T*
#define QS_SHARED(T, name, N) static __attribute__((address_space(3))) T name[N]
#endif
#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      ((qs_u32)__nvvm_read_ptx_sreg_ctaid_x())
#define QS_BLOCK_IDX_Y()      ((qs_u32)__nvvm_read_ptx_sreg_ctaid_y())
#define QS_BLOCK_IDX_Z()      ((qs_u32)__nvvm_read_ptx_sreg_ctaid_z())
#define QS_THREAD_IDX_X()     ((qs_u32)__nvvm_read_ptx_sreg_tid_x())
#define QS_THREAD_IDX_Y()     ((qs_u32)__nvvm_read_ptx_sreg_tid_y())
#define QS_THREAD_IDX_Z()     ((qs_u32)__nvvm_read_ptx_sreg_tid_z())
#define QS_BLOCK_DIM_X()      ((qs_u32)__nvvm_read_ptx_sreg_ntid_x())
#define QS_BLOCK_DIM_Y()      ((qs_u32)__nvvm_read_ptx_sreg_ntid_y())
#define QS_BLOCK_DIM_Z()      ((qs_u32)__nvvm_read_ptx_sreg_ntid_z())
#define QS_THREAD_IDX_FLAT()  (QS_THREAD_IDX_Y() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_HW_LANE_ID()       (QS_THREAD_IDX_FLAT() & 31u)
#define QS_HW_WARP_ID()       (QS_THREAD_IDX_FLAT() >> 5u)

#define QS_FENCE_TG()         asm volatile("membar.cta;" ::: "memory")
#define QS_FENCE_DEV()        asm volatile("membar.gl;" ::: "memory")
#define QS_BARRIER_TG()       asm volatile("bar.sync 0;" ::: "memory")
#define QS_BARRIER_DEV()      asm volatile("membar.gl;\nbar.sync 0;" ::: "memory")

QS_FUNC QS_FORCEINLINE float qs_ptx_shfl_xor_f32(float v, int mask) {
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(mask));
    return r;
}
QS_FUNC QS_FORCEINLINE float qs_ptx_shfl_down_f32(float v, int delta) {
    float r;
    asm("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(delta));
    return r;
}
QS_FUNC QS_FORCEINLINE float qs_ptx_shfl_idx_f32(float v, int lane) {
    float r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane));
    return r;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_ptx_shfl_xor_u32(qs_u32 v, int mask) {
    qs_u32 r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(mask));
    return r;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_ptx_shfl_down_u32(qs_u32 v, int delta) {
    qs_u32 r;
    asm("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(delta));
    return r;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_ptx_shfl_idx_u32(qs_u32 v, int lane) {
    qs_u32 r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(lane));
    return r;
}

#define QS_SHFL_XOR_F32(v, mask)   qs_ptx_shfl_xor_f32((v), (int)(mask))
#define QS_SHFL_DOWN_F32(v, delta) qs_ptx_shfl_down_f32((v), (int)(delta))
#define QS_SHFL_IDX_F32(v, lane)   qs_ptx_shfl_idx_f32((v), (int)(lane))
#define QS_SHFL_XOR_U32(v, mask)   qs_ptx_shfl_xor_u32((v), (int)(mask))
#define QS_SHFL_DOWN_U32(v, delta) qs_ptx_shfl_down_u32((v), (int)(delta))
#define QS_SHFL_IDX_U32(v, lane)   qs_ptx_shfl_idx_u32((v), (int)(lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_or(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED);
}

#elif defined(__HIP__) && defined(__AMDGCN__)
#define QS_DEVICE             __attribute__((device)) inline
#define QS_FUNC               __attribute__((device)) static inline QS_UNUSED
#define QS_EXTERN_DEVICE      extern "C" __attribute__((device))
#define QS_KERNEL             extern "C" __attribute__((global)) void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) __attribute__((shared)) T name[N]

// Non-deprecated Clang builtin: 32u on RDNA 4 Wave32, 64u on RDNA 4 Wave64 / CDNA3.
#define QS_HW_WARP_SIZE       ((qs_u32)__builtin_amdgcn_wavefrontsize())
#define QS_BLOCK_IDX_X()      ((qs_u32)__builtin_amdgcn_workgroup_id_x())
#define QS_BLOCK_IDX_Y()      ((qs_u32)__builtin_amdgcn_workgroup_id_y())
#define QS_BLOCK_IDX_Z()      ((qs_u32)__builtin_amdgcn_workgroup_id_z())
#define QS_THREAD_IDX_X()     ((qs_u32)__builtin_amdgcn_workitem_id_x())
#define QS_THREAD_IDX_Y()     ((qs_u32)__builtin_amdgcn_workitem_id_y())
#define QS_THREAD_IDX_Z()     ((qs_u32)__builtin_amdgcn_workitem_id_z())
#define QS_BLOCK_DIM_X()      ((qs_u32)__builtin_amdgcn_workgroup_size_x())
#define QS_BLOCK_DIM_Y()      ((qs_u32)__builtin_amdgcn_workgroup_size_y())
#define QS_BLOCK_DIM_Z()      ((qs_u32)__builtin_amdgcn_workgroup_size_z())
#define QS_THREAD_IDX_FLAT()  (QS_THREAD_IDX_Y() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_HW_LANE_ID()       (QS_THREAD_IDX_FLAT() & (QS_HW_WARP_SIZE - 1u))
#define QS_HW_WARP_ID()       (QS_THREAD_IDX_FLAT() / QS_HW_WARP_SIZE)

// Release/acquire fences wrap s_barrier so LDS/device stores cannot reorder past the barrier.
#define QS_FENCE_TG()         __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup")
#define QS_FENCE_DEV()        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "agent")
#define QS_BARRIER_TG()       do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)
#define QS_BARRIER_DEV()      do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); } while (0)

// Raw hardware-lane bpermute plus mode-coherent sub-group / wave shuffle helpers.
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_bpermute_u32(qs_u32 v, qs_u32 hw_lane) {
    return (qs_u32)__builtin_amdgcn_ds_bpermute((int)(hw_lane << 2u), (int)v);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_shfl_idx_u32(qs_u32 v, qs_u32 lane) {
#if !defined(QS_FAST_MATH)
    qs_u32 base = QS_HW_LANE_ID() & ~31u;
    return qs_amd_bpermute_u32(v, base | (lane & 31u));
#else
    return qs_amd_bpermute_u32(v, lane);
#endif
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_shfl_xor_u32(qs_u32 v, qs_u32 mask) {
    return qs_amd_bpermute_u32(v, QS_HW_LANE_ID() ^ mask);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_shfl_down_u32(qs_u32 v, qs_u32 delta) {
#if !defined(QS_FAST_MATH)
    qs_u32 sub_lane = QS_HW_LANE_ID() & 31u;
    qs_u32 src = sub_lane + delta;
    if (src >= 32u) src = sub_lane;
    return qs_amd_bpermute_u32(v, (QS_HW_LANE_ID() & ~31u) | src);
#else
    qs_u32 src = QS_HW_LANE_ID() + delta;
    if (src >= QS_HW_WARP_SIZE) src = QS_HW_LANE_ID();
    return qs_amd_bpermute_u32(v, src);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_amd_shfl_idx_f32(float v, qs_u32 lane) {
    union { float f; qs_u32 u; } a, b;
    a.f = v;
    b.u = qs_amd_shfl_idx_u32(a.u, lane);
    return b.f;
}
QS_FUNC QS_FORCEINLINE float qs_amd_shfl_xor_f32(float v, qs_u32 mask) {
    union { float f; qs_u32 u; } a, b;
    a.f = v;
    b.u = qs_amd_shfl_xor_u32(a.u, mask);
    return b.f;
}
QS_FUNC QS_FORCEINLINE float qs_amd_shfl_down_f32(float v, qs_u32 delta) {
    union { float f; qs_u32 u; } a, b;
    a.f = v;
    b.u = qs_amd_shfl_down_u32(a.u, delta);
    return b.f;
}

#define QS_SHFL_XOR_F32(v, mask)   qs_amd_shfl_xor_f32((v), (qs_u32)(mask))
#define QS_SHFL_DOWN_F32(v, delta) qs_amd_shfl_down_f32((v), (qs_u32)(delta))
#define QS_SHFL_IDX_F32(v, lane)   qs_amd_shfl_idx_f32((v), (qs_u32)(lane))
#define QS_SHFL_XOR_U32(v, mask)   qs_amd_shfl_xor_u32((v), (qs_u32)(mask))
#define QS_SHFL_DOWN_U32(v, delta) qs_amd_shfl_down_u32((v), (qs_u32)(delta))
#define QS_SHFL_IDX_U32(v, lane)   qs_amd_shfl_idx_u32((v), (qs_u32)(lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_or(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED);
}

#elif defined(QS_HOST_ABI_CHECK)
// Host C++14 compile-time ABI & signature verification target (no device intrinsics executed).
#define QS_DEVICE             inline
#define QS_FUNC               static inline
#define QS_EXTERN_DEVICE      extern "C"
#define QS_KERNEL             extern "C" void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) T name[N]
#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      0u
#define QS_BLOCK_IDX_Y()      0u
#define QS_BLOCK_IDX_Z()      0u
#define QS_THREAD_IDX_X()     0u
#define QS_THREAD_IDX_Y()     0u
#define QS_THREAD_IDX_Z()     0u
#define QS_BLOCK_DIM_X()      1u
#define QS_BLOCK_DIM_Y()      1u
#define QS_BLOCK_DIM_Z()      1u
#define QS_THREAD_IDX_FLAT()  0u
#define QS_HW_LANE_ID()       0u
#define QS_HW_WARP_ID()       0u
#define QS_FENCE_TG()         ((void)0)
#define QS_FENCE_DEV()        ((void)0)
#define QS_BARRIER_TG()       ((void)0)
#define QS_BARRIER_DEV()      ((void)0)
#define QS_SHFL_XOR_F32(v, mask)   ((void)(mask), (v))
#define QS_SHFL_DOWN_F32(v, delta) ((void)(delta), (v))
#define QS_SHFL_IDX_F32(v, lane)   ((void)(lane), (v))
#define QS_SHFL_XOR_U32(v, mask)   ((void)(mask), (v))
#define QS_SHFL_DOWN_U32(v, delta) ((void)(delta), (v))
#define QS_SHFL_IDX_U32(v, lane)   ((void)(lane), (v))

#else
#error "Unsupported target for qs_kernel.h (expected Metal MSL, CUDA NVRTC/Clang/NVPTX, AMD HIP AMDGCN, or QS_HOST_ABI_CHECK)"
#endif

QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_to_bits(float x) {
    union { float f; qs_u32 u; } cvt;
    cvt.f = x;
    return cvt.u;
}
QS_FUNC QS_FORCEINLINE float qs_bits_to_f32(qs_u32 b) {
    union { qs_u32 u; float f; } cvt;
    cvt.u = b;
    return cvt.f;
}
QS_FUNC QS_FORCEINLINE float qs_fabs(float x) {
    return qs_bits_to_f32(qs_f32_to_bits(x) & 0x7fffffffu);
}
QS_FUNC QS_FORCEINLINE float qs_fmax(float a, float b) {
    if (a != a) return b;
    if (b != b) return a;
    return a > b ? a : b;
}
QS_FUNC QS_FORCEINLINE float qs_rint_rne(float x) {
#if defined(__CUDACC_RTC__)
    return rintf(x);
#else
    return __builtin_rintf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_fma(float a, float b, float c) {
#if defined(__CUDACC_RTC__)
    return fmaf(a, b, c);
#else
    return __builtin_fmaf(a, b, c);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_sqrt_precise_f32(float x) {
#if defined(__CUDACC_RTC__)
    return sqrtf(x);
#else
    return __builtin_sqrtf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_rsqrt_precise(float x) {
    return 1.0f / qs_sqrt_precise_f32(x);
}
// Hardware precise reciprocal sqrt: metal::precise::rsqrt on Metal, 1.0f / sqrt(x) on non-Metal.
QS_FUNC QS_FORCEINLINE float qs_hw_precise_rsqrt_f32(float x) { return qs_rsqrt_precise(x); }
// Metal transcendentals: `metal::{rsqrt,exp,tanh,cos,sin}` follow compile math mode (precise under Safe);
// `metal::fast::exp` is explicitly fast. Non-Metal freestanding deletes transcendentals.
QS_FUNC QS_FORCEINLINE float qs_rsqrt_f32(float x) { return qs_rsqrt_precise(x); }
#if defined(__has_builtin)
#  if __has_builtin(__builtin_amdgcn_cosf)
#    define QS_AMDGCN_REAL_DEVICE 1
#  endif
#endif
QS_FUNC QS_FORCEINLINE float qs_clamp_f32(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : ((x == x) ? x : lo));
}
QS_FUNC QS_FORCEINLINE float qs_max_f32(float a, float b) {
    return qs_fmax(a, b);
}
QS_FUNC QS_FORCEINLINE float qs_min_f32(float a, float b) {
    if (a != a) return b;
    if (b != b) return a;
    return a < b ? a : b;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_min_u32(qs_u32 a, qs_u32 b) {
    return (a < b) ? a : b;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_max_u32(qs_u32 a, qs_u32 b) {
    return (a > b) ? a : b;
}
#if (defined(__CUDA_ARCH__) && !defined(__CUDACC_RTC__)) || (defined(__NVPTX__) && !defined(__CUDACC_RTC__)) || (defined(__HIP__) && defined(__AMDGCN__) && defined(QS_AMDGCN_REAL_DEVICE))
// Option (c): Freestanding NVPTX (--nocudalib) and AMDGCN (-nogpulib) have no libdevice/ocml
// math library. Refuse transcendental calls at compile time rather than silently lowering
// precise or safe-mode helpers to hardware .approx instructions.
#define QS_FREESTANDING_NO_TRANSCENDENTALS 1
QS_FUNC float qs_exp_f32(float) = delete;
QS_FUNC float qs_exp_precise_f32(float) = delete;
QS_FUNC float qs_log_f32(float) = delete;
QS_FUNC float qs_log_precise_f32(float) = delete;
QS_FUNC float qs_exp2_f32(float) = delete;
QS_FUNC float qs_fast_exp_f32(float) = delete;
QS_FUNC float qs_fast_exp2_f32(float) = delete;
QS_FUNC float qs_tanh_f32(float) = delete;
QS_FUNC float qs_tanh_precise_f32(float) = delete;
QS_FUNC float qs_cos_f32(float) = delete;
QS_FUNC float qs_sin_f32(float) = delete;
QS_FUNC float qs_exp2_precise_f32(float) = delete;
QS_FUNC float qs_log2_precise_f32(float) = delete;
QS_FUNC float qs_cos_precise_f32(float) = delete;
QS_FUNC float qs_sin_precise_f32(float) = delete;
QS_FUNC float qs_sigmoid_precise_f32(float) = delete;
QS_FUNC float qs_silu_precise_f32(float) = delete;
QS_FUNC float qs_softplus_thresh20_precise_f32(float) = delete;
#else
QS_FUNC QS_FORCEINLINE float qs_exp_f32(float x) {
#if defined(__CUDACC_RTC__)
    return expf(x);
#else
    return __builtin_expf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_exp_precise_f32(float x) {
    return qs_exp_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_log_f32(float x) {
#if defined(__CUDACC_RTC__)
    return logf(x);
#else
    return __builtin_logf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_log_precise_f32(float x) {
    return qs_log_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_exp2_f32(float x) {
#if defined(__CUDACC_RTC__)
    return exp2f(x);
#else
    return __builtin_exp2f(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_fast_exp_f32(float x) {
    return qs_exp_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_fast_exp2_f32(float x) {
    return qs_exp2_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_tanh_f32(float x) {
#if defined(__CUDACC_RTC__)
    return tanhf(x);
#else
    return __builtin_tanhf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_tanh_precise_f32(float x) {
    return qs_tanh_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_cos_f32(float x) {
#if defined(__CUDACC_RTC__)
    return cosf(x);
#else
    return __builtin_cosf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_sin_f32(float x) {
#if defined(__CUDACC_RTC__)
    return sinf(x);
#else
    return __builtin_sinf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_exp2_precise_f32(float x) {
    return qs_exp2_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_log2_precise_f32(float x) {
#if defined(__CUDACC_RTC__)
    return log2f(x);
#else
    return __builtin_log2f(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_cos_precise_f32(float x) { return qs_cos_f32(x); }
QS_FUNC QS_FORCEINLINE float qs_sin_precise_f32(float x) { return qs_sin_f32(x); }
QS_FUNC QS_FORCEINLINE float qs_sigmoid_precise_f32(float x) { return 1.0f / (1.0f + qs_exp_precise_f32(-x)); }
QS_FUNC QS_FORCEINLINE float qs_silu_precise_f32(float x) { return x / (1.0f + qs_exp_precise_f32(-x)); }
QS_FUNC QS_FORCEINLINE float qs_softplus_thresh20_precise_f32(float x) { return (x > 20.0f) ? x : qs_log_precise_f32(1.0f + qs_exp_precise_f32(x)); }
#endif
#undef QS_AMDGCN_REAL_DEVICE

#endif // __METAL_VERSION__

// Single-owner numeric and block-geometry constants (#922 PR 5: L01, L03, L06-L12, PD10).
// Every `QS_BLOCK_BYTES_*` and `QS_FP8_BLOCK128_*` define is verified against
// `packages/quickformats/src/registry.zig` in `quickgroup-fusion-test`.
#define QS_LOG2E_F                   1.4426950408889634f
#define QS_F32_LOWEST                (-3.402823466e+38f)
#define QS_BLOCK_BYTES_GGUF_Q4_0     18u
#define QS_BLOCK_BYTES_GGUF_Q8_0     34u
#define QS_BLOCK_BYTES_Q8_1_F32      40u
#define QS_BLOCK_BYTES_MXFP4         17u
#define QS_BLOCK_BYTES_GGUF_Q4_K     144u
#define QS_BLOCK_BYTES_NVFP4         148u
#define QS_BLOCK_BYTES_HINT8_H256    260u
#define QS_BLOCK_BYTES_HINT4XL_REC   148u
#define QS_FP8_BLOCK128_N            128u
#define QS_FP8_BLOCK128_K            128u

// Single-owner bitwise IEEE-754 predicates (`qs_isnan_f32_bits`, `qs_isnan_f32`,
// `qs_isfinite`, `qs_qnan_f32`), MLX float order key (`qs_f32_bits_to_order_key`),
// MLX scalar max/min (`qs_fmax_mlx_{ge,gt}`, `qs_fmin_mlx_{le,lt}`), and non-finite
// propagation helpers live in `src/metal/qs_nonfinite.h` (zero duplicate definitions).
// SPDX-License-Identifier: Apache-2.0
// Quicksilver Single-Owner Non-Finite Propagation & MLX Float-Ordering Header
// (`src/metal/qs_nonfinite.h`).
//
// Invariant: a NaN or Inf entering a GPU kernel is either passed on in its output
// or sets the kernel's overflow/non-finite flag; it never silently becomes a finite value.
//
// Single authoritative owner (included by `packages/groups/common/include/qs_kernel.h`
// and directly usable by standalone Metal 3.2/4.0, CUDA/HIP, and host C/C++14 code):
//   - Bitwise NaN/Inf/finite predicates & canonical qNaN (`qs_isnan_f32_bits`,
//     `qs_isnan_f32`, `qs_is_nan_f32`, `qs_isfinite`, `qs_is_nonfinite_f32`,
//     `qs_is_inf_f32`, `qs_qnan_f32`).
//   - Single MLX 0.33.0 float order key (`qs_f32_bits_to_order_key`), where -0.0, +0.0,
//     and all f32 subnormals (`(u & 0x7F800000u) == 0u`) collapse to `0x80000000u` to
//     match Apple GPU hardware DAZ/FTZ identically across `precise`, `mlx_safe`, and `fast`.
//   - MLX 0.33.0 scalar max/min/clamp/relu helpers built strictly on that one order key:
//       * `qs_fmax_mlx_ge` / `qs_fmin_mlx_le` -> MLX CumMax/CumMin & Reduce Max/Min
//       * `qs_fmax_mlx_gt` / `qs_fmin_mlx_lt` (and `qs_max_nan_f32` / `qs_min_nan_f32`)
//         -> MLX binary_ops.h Maximum / Minimum
//       * `qs_clamp_nan_f32` -> MLX clip(x, lo, hi) = Minimum(Maximum(x, lo), hi)
//       * `qs_relu_nan_f32`  -> MLX nn.relu(x) = Maximum(x, 0.0f)
//       * `qs_floor_nonfinite_f32` -> positive-floor clamp letting NaN and -Inf pass through
//   - Safe masked-empty division (`qs_safe_div_or_zero_f32`) preserving non-finite
//     numerators (including NaN from `V` on fully masked rows where `denom == +/-0.0f`).
//   - Metal simdgroup NaN-propagating reductions (`qs_simd_max_nan_f32`,
//     `qs_simd_min_nan_f32`) returning canonical `0x7FC00000u` qNaN (matching MLX
//     reduce max/min).
//   - Scale of a symmetric int8 block: max of |x| and floor on the bits (`qs_abs_bits_f32`,
//     `qs_absmax_bits_f32`, `qs_simd_absmax_f32` on Metal, `qs_floor_scale_f32`).
//   - DET_I32=2 poison flag (`QS_DET2_POISON_BIT` / `qs_det2_mark_poison`).
//
// Strictly C++14 (and C11 on host) compatible; zero RTTI, exceptions, or stack allocas.

#ifndef QS_NONFINITE_H
#define QS_NONFINITE_H

#if defined(QS_KERNEL_H)

typedef qs_u32 qs_nf_u32;
typedef qs_i32 qs_nf_i32;

#define QS_NF_FUNC QS_FUNC QS_FORCEINLINE

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    return qs_f32_to_bits(x);
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    return qs_bits_to_f32(b);
}

#elif defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>

typedef uint qs_nf_u32;
typedef int  qs_nf_i32;

#define QS_NF_FUNC static inline __attribute__((always_inline)) __attribute__((unused))

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    return as_type<uint>(x);
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    return as_type<float>(b);
}

#else
// Standalone host C / C++14 target (e.g. CPU reference or unit test harnesses).
#include <stdint.h>
#if !defined(__cplusplus)
#include <stdbool.h>
#endif

typedef uint32_t qs_nf_u32;
typedef int32_t  qs_nf_i32;

#if defined(__clang__) || defined(__GNUC__)
#define QS_NF_FUNC static inline __attribute__((always_inline)) __attribute__((unused))
#else
#define QS_NF_FUNC static inline
#endif

QS_NF_FUNC qs_nf_u32 qs_nf_f32_to_bits(float x) {
    qs_nf_u32 u = 0u;
#if defined(__has_builtin)
#if __has_builtin(__builtin_memcpy)
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
#endif
#endif
    union { float f; qs_nf_u32 u; } cvt;
    cvt.f = x;
    return cvt.u;
}

QS_NF_FUNC float qs_nf_bits_to_f32(qs_nf_u32 b) {
    float f = 0.0f;
#if defined(__has_builtin)
#if __has_builtin(__builtin_memcpy)
    __builtin_memcpy(&f, &b, sizeof(f));
    return f;
#endif
#endif
    union { qs_nf_u32 u; float f; } cvt;
    cvt.u = b;
    return cvt.f;
}

#endif

#define QS_NF_EXP_MASK_F32   0x7F800000u
#define QS_NF_ABS_MASK_F32   0x7FFFFFFFu
#define QS_NF_QNAN_BITS_F32  0x7FC00000u

// DET_I32=2 MoE overflow/poison flag bits on `y_ovf[0]`:
//   - bit 0 (`1u`): finite fixed-point accumulator overflow
//   - bit 1 (`2u`): non-finite (NaN/Inf) poison so finalize propagates NaN instead of clamping
#define QS_DET2_OVERFLOW_BIT 1u
#define QS_DET2_POISON_BIT   2u

// ── Single-owner bitwise IEEE-754 predicates & canonical qNaN (#922, #1190) ──

// True iff raw IEEE-754 f32 bits `b` encode any NaN (quiet or signaling, either sign).
QS_NF_FUNC bool qs_isnan_f32_bits(qs_nf_u32 b) {
    return (b & QS_NF_ABS_MASK_F32) > QS_NF_EXP_MASK_F32;
}

// True iff `x` is IEEE-754 NaN (quiet or signaling, either sign); immune to `-ffast-math`.
QS_NF_FUNC bool qs_isnan_f32(float x) {
    return qs_isnan_f32_bits(qs_nf_f32_to_bits(x));
}

// Alias for `qs_isnan_f32(x)` sharing the single bit predicate.
QS_NF_FUNC bool qs_is_nan_f32(float x) {
    return qs_isnan_f32(x);
}

// True iff `x` is finite (neither +/-Inf nor NaN); raw bit mask, immune to `-ffast-math`.
QS_NF_FUNC bool qs_isfinite(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_EXP_MASK_F32) != QS_NF_EXP_MASK_F32;
}

// True iff `x` is +/-Inf or NaN; exact logical complement of `qs_isfinite(x)`.
QS_NF_FUNC bool qs_is_nonfinite_f32(float x) {
    return !qs_isfinite(x);
}

// True iff `x` is +/-Inf.
QS_NF_FUNC bool qs_is_inf_f32(float x) {
    return (qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
}

// Canonical IEEE-754 quiet NaN (`0x7FC00000u`).
QS_NF_FUNC float qs_qnan_f32(void) {
    return qs_nf_bits_to_f32(QS_NF_QNAN_BITS_F32);
}

// ── Single-owner MLX 0.33.0 float order key & scalar max/min (#922, #1190) ──
//
// Bit-level NaN detection (`qs_isnan_f32_bits`) and integer order-key comparison
// (`qs_f32_bits_to_order_key`) keep semantics identical across `precise`, `mlx_safe`,
// and `fast` and independent of hardware DAZ/FTZ:
//   - -0.0, +0.0, and all f32 subnormals (`(u & 0x7F800000u) == 0u`) collapse to `0x80000000u`.
//   - Normal and +/-Inf values preserve exact IEEE-754 ascending unsigned order.
QS_NF_FUNC qs_nf_u32 qs_f32_bits_to_order_key(qs_nf_u32 u) {
    if ((u & QS_NF_EXP_MASK_F32) == 0u) return 0x80000000u;
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

// Maximum matching MLX 0.33.0 `CumMax::combine(cur, prev)` and `Reduce Max::operator()(acc, val)`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if either arg is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select first arg `a` (`>=`).
QS_NF_FUNC float qs_fmax_mlx_ge(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua) || qs_isnan_f32_bits(ub)) return qs_qnan_f32();
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) >= qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Minimum matching MLX 0.33.0 `CumMin::combine(cur, prev)` and `Reduce Min::operator()(acc, val)`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if either arg is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select first arg `a` (`<=`).
QS_NF_FUNC float qs_fmin_mlx_le(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua) || qs_isnan_f32_bits(ub)) return qs_qnan_f32();
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) <= qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Binary elementwise max matching MLX 0.33.0 `binary_ops.h Maximum(a, b)` and `clip`:
//   - NaN payload: preserves `a`'s exact NaN bits if `a` is NaN, else `b`'s exact NaN bits if `b` is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select second arg `b` (`>`).
QS_NF_FUNC float qs_fmax_mlx_gt(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua)) return qs_nf_bits_to_f32(ua);
    if (qs_isnan_f32_bits(ub)) return qs_nf_bits_to_f32(ub);
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) > qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Binary elementwise min matching MLX 0.33.0 `binary_ops.h Minimum(a, b)` and `clip`:
//   - NaN payload: preserves `a`'s exact NaN bits if `a` is NaN, else `b`'s exact NaN bits if `b` is NaN.
//   - +/-0, subnormals, ties: all zeros/subnormals share key `0x80000000u`; ties select second arg `b` (`<`).
QS_NF_FUNC float qs_fmin_mlx_lt(float a, float b) {
    const qs_nf_u32 ua = qs_nf_f32_to_bits(a);
    const qs_nf_u32 ub = qs_nf_f32_to_bits(b);
    if (qs_isnan_f32_bits(ua)) return qs_nf_bits_to_f32(ua);
    if (qs_isnan_f32_bits(ub)) return qs_nf_bits_to_f32(ub);
    return qs_nf_bits_to_f32((qs_f32_bits_to_order_key(ua) < qs_f32_bits_to_order_key(ub)) ? ua : ub);
}

// Convenience aliases delegating directly to `qs_fmax_mlx_gt` / `qs_fmin_mlx_lt`
// (MLX `binary_ops.h Maximum` / `Minimum`: preserves `a`-then-`b` NaN payload, ties select `b`,
// +/-0 and subnormals share key `0x80000000u`).
QS_NF_FUNC float qs_max_nan_f32(float a, float b) {
    return qs_fmax_mlx_gt(a, b);
}

QS_NF_FUNC float qs_min_nan_f32(float a, float b) {
    return qs_fmin_mlx_lt(a, b);
}

// NaN-propagating clamp matching MLX 0.33.0 `clip(x, lo, hi)` = `Minimum(Maximum(x, lo), hi)`:
//   - NaN payload: preserves exact NaN bits (`x` first, then `lo`, then `hi`).
//   - +/-0, subnormals, ties: shares `qs_f32_bits_to_order_key` (`0x80000000u`); ties select `lo`
//     on the lower bound and `hi` on the upper bound.
QS_NF_FUNC float qs_clamp_nan_f32(float x, float lo, float hi) {
    return qs_fmin_mlx_lt(qs_fmax_mlx_gt(x, lo), hi);
}

// NaN-propagating ReLU matching MLX 0.33.0 `nn.relu(x)` = `Maximum(x, 0.0f)`:
//   - NaN payload: preserves `x`'s exact NaN bit pattern verbatim.
//   - +/-0, subnormals, ties: -0.0, all f32 subnormals (DAZ/FTZ), and values < 0 map to +0.0f.
//   - On Apple Metal safe math (`precise`, `mlx_safe`, `mlx_stock` — all define
//     `QS_REQUIRE_PRECISE=1` with `-fmetal-math-mode=safe` and no fast-math), `fcmp ole` +
//     `select` is bit-identical (Apple GPU hardware DAZ/FTZ flushes positive subnormals to
//     `+0.0f` before the compare) while avoiding bitcast/integer overhead; `.fast` and host
//     targets keep the bitwise order-key path.
QS_NF_FUNC float qs_relu_nan_f32(float x) {
#if defined(__METAL_VERSION__) && defined(QS_REQUIRE_PRECISE) && !defined(__FAST_MATH__) && !defined(QS_FAST_MATH)
    return (!(x <= 0.0f)) ? x : 0.0f;
#else
    return qs_fmax_mlx_gt(x, 0.0f);
#endif
}

// Non-finite-preserving floor (e.g. `max(v, 1e-20f)` on positive scale/variance denominators):
//   - Unlike MLX `Maximum(x, lo)` (`qs_max_nan_f32`), which maps `-Inf` to `lo`, this helper
//     lets BOTH `NaN` and `-Inf` (as well as `+Inf`) pass through verbatim so negative-infinity
//     scale inputs are never silently clamped to a finite floor.
//   - NaN payload: preserves `x`'s exact NaN bits if `x` is NaN, else `lo`'s if `lo` is NaN.
//   - Finite `x` with non-NaN `lo`: matches `qs_fmax_mlx_gt(x, lo)`.
QS_NF_FUNC float qs_floor_nonfinite_f32(float x, float lo) {
#if defined(__METAL_VERSION__) && defined(QS_REQUIRE_PRECISE) && !defined(__FAST_MATH__) && !defined(QS_FAST_MATH)
    if (qs_isnan_f32(lo)) return qs_isnan_f32(x) ? x : lo;
    return ((x > lo) || !(x >= -3.402823466e+38f)) ? x : lo;
#else
    const qs_nf_u32 ux = qs_nf_f32_to_bits(x);
    const qs_nf_u32 ulo = qs_nf_f32_to_bits(lo);
    if (qs_isnan_f32_bits(ux)) return qs_nf_bits_to_f32(ux);
    if (qs_isnan_f32_bits(ulo)) return qs_nf_bits_to_f32(ulo);
    if (qs_is_inf_f32(x)) return qs_nf_bits_to_f32(ux);
    return qs_fmax_mlx_gt(x, lo);
#endif
}

// ── Max of |x| and the floor of a symmetric int8 scale, on the bits ──
//
// For non-negative floats the order of the bits as uint is the order of the values, and every NaN sorts above
// +Inf, which sorts above every finite value. So one integer max keeps a NaN or an Inf without a test of its own,
// where `max(float, float)` and `simd_max(float)` drop a NaN. Fast math cannot change it.
//
//     uint m = qs_abs_bits_f32(v0);                // the first value: no max
//     m = qs_absmax_bits_f32(m, v1);               // one call for each further value
//     const float a = qs_simd_absmax_f32(m);       // Metal: over the simdgroup
//     const float s = qs_floor_scale_f32(a / 127.0f, 1e-20f);

// Bits of |x|: the start of a max. (The Metal compiler does not remove a max with 0u.)
QS_NF_FUNC qs_nf_u32 qs_abs_bits_f32(float x) {
    return qs_nf_f32_to_bits(x) & QS_NF_ABS_MASK_F32;
}

// Max of `acc` (bits of a max of |x|) and the bits of |x|.
QS_NF_FUNC qs_nf_u32 qs_absmax_bits_f32(qs_nf_u32 acc, float x) {
    const qs_nf_u32 u = qs_abs_bits_f32(x);
#if defined(__METAL_VERSION__)
    return metal::max(acc, u);
#else
    return (acc > u) ? acc : u;
#endif
}

// `max(q, lo)` for a scale `q` that is +0, positive or NaN, and a floor `lo` that is a positive normal number.
//   - A NaN or +Inf in `q` passes through.
//   - Finite `q`: the bits of the float max. A subnormal `q` is below every allowed `lo`, so it does not matter
//     whether the hardware flushes subnormals.
//   - `lo` must not be 0 or subnormal: then a subnormal `q` would pass here where a flushing float max returns `lo`.
QS_NF_FUNC float qs_floor_scale_f32(float q, float lo) {
    const qs_nf_u32 uq = qs_nf_f32_to_bits(q);
    const qs_nf_u32 ulo = qs_nf_f32_to_bits(lo);
#if defined(__METAL_VERSION__)
    return qs_nf_bits_to_f32(metal::max(uq, ulo));
#else
    return qs_nf_bits_to_f32((uq > ulo) ? uq : ulo);
#endif
}

// Safe division for masked-empty attention/softmax rows where `denom` may be exact +/-0.0f:
//   - All NaN, +/-Inf, and +/-0.0f denominator cases are resolved purely on raw IEEE-754
//     `uint32_t` bits BEFORE `num / denom`, so `-ffast-math` (`nnan`/`ninf`/`arcp`) can never
//     fold `1.0f / NaN`, `Inf / Inf`, or `NaN / 0.0f` to finite values on any CPU or GPU.
//   - Returns +0.0f ONLY when `denom` is +/-0.0f AND `qs_isfinite(num)` is true.
//   - If `num` is NaN (including fully masked rows where `denom == +/-0.0f` and `V` has NaN),
//     preserves `num`'s exact NaN bit pattern.
//   - If `denom` is NaN, preserves `denom`'s exact NaN bit pattern.
//   - If `num` and `denom` are both +/-Inf, returns canonical `0x7FC00000u` qNaN.
//   - If `num` is +/-Inf and `denom` is finite (including +/-0.0f), returns +/-Inf with XOR sign.
//   - If `num` is finite and `denom` is +/-Inf, returns +/-0.0f with XOR sign.
//   - Note: under `-ffast-math` (`arcp`), the final `num / denom` may lower to a reciprocal
//     multiply (fine for `mlx_safe`, which keeps precise division).
QS_NF_FUNC float qs_safe_div_or_zero_f32(float num, float denom) {
    const qs_nf_u32 un = qs_nf_f32_to_bits(num);
    const qs_nf_u32 ud = qs_nf_f32_to_bits(denom);
    const bool num_nan = qs_isnan_f32_bits(un);
    const bool den_nan = qs_isnan_f32_bits(ud);
    const bool num_inf = (un & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
    const bool den_inf = (ud & QS_NF_ABS_MASK_F32) == QS_NF_EXP_MASK_F32;
    const bool den_zero = (ud & QS_NF_ABS_MASK_F32) == 0u;
    const qs_nf_u32 sign = (un ^ ud) & 0x80000000u;
    if (num_nan) return qs_nf_bits_to_f32(un);
    if (den_nan) return qs_nf_bits_to_f32(ud);
    if (num_inf && den_inf) return qs_qnan_f32();
    if (num_inf) return qs_nf_bits_to_f32(sign | QS_NF_EXP_MASK_F32);
    if (den_inf) return qs_nf_bits_to_f32(sign);
    if (den_zero) return 0.0f;
    return num / denom;
}

#if defined(__METAL_VERSION__)

// NaN-propagating 32-lane simdgroup max matching MLX 0.33.0 `Reduce Max`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if ANY lane is NaN.
//   - When all lanes are non-NaN, delegates to hardware `metal::simd_max(v)` (safe under both
//     `MTLMathModeSafe` and `-fmetal-math-mode=fast`).
QS_NF_FUNC float qs_simd_max_nan_f32(float v) {
    const bool any_nan = metal::simd_any(qs_isnan_f32(v));
    const qs_nf_u32 umax = qs_nf_f32_to_bits(metal::simd_max(v));
    return qs_nf_bits_to_f32(any_nan ? QS_NF_QNAN_BITS_F32 : umax);
}

// NaN-propagating 32-lane simdgroup min matching MLX 0.33.0 `Reduce Min`:
//   - NaN payload: returns canonical quiet NaN `0x7FC00000u` (`qs_qnan_f32()`) if ANY lane is NaN.
//   - When all lanes are non-NaN, delegates to hardware `metal::simd_min(v)` (safe under both
//     `MTLMathModeSafe` and `-fmetal-math-mode=fast`).
QS_NF_FUNC float qs_simd_min_nan_f32(float v) {
    const bool any_nan = metal::simd_any(qs_isnan_f32(v));
    const qs_nf_u32 umin = qs_nf_f32_to_bits(metal::simd_min(v));
    return qs_nf_bits_to_f32(any_nan ? QS_NF_QNAN_BITS_F32 : umin);
}

// Max over the simdgroup of the bits that `qs_absmax_bits_f32` gives, as a float. NaN in any lane gives NaN.
QS_NF_FUNC float qs_simd_absmax_f32(qs_nf_u32 lane_bits) {
    return qs_nf_bits_to_f32(metal::simd_max(lane_bits));
}

// Atomically OR `QS_DET2_POISON_BIT` into `y_ovf[0]` (device `atomic_uint*` or `uint*`).
QS_NF_FUNC void qs_det2_mark_poison(device metal::atomic_uint* ovf_flag) {
    metal::atomic_fetch_or_explicit(ovf_flag, QS_DET2_POISON_BIT, metal::memory_order_relaxed);
}

QS_NF_FUNC void qs_det2_mark_poison(device uint* ovf_flag) {
    metal::atomic_fetch_or_explicit(
        reinterpret_cast<device metal::atomic_uint*>(ovf_flag),
        QS_DET2_POISON_BIT,
        metal::memory_order_relaxed);
}

#elif defined(QS_KERNEL_H) && !defined(QS_HOST_ABI_CHECK)

QS_NF_FUNC void qs_det2_mark_poison(QS_GLOBAL_PTR(qs_u32) ovf_flag) {
    (void)qs_atomic_or_u32(ovf_flag, QS_DET2_POISON_BIT);
}

#else

QS_NF_FUNC void qs_det2_mark_poison(qs_nf_u32* ovf_flag) {
    *ovf_flag |= QS_DET2_POISON_BIT;
}

#endif

#endif // QS_NONFINITE_H



QS_FUNC QS_FORCEINLINE float qs_neg_inf_f32() {
    return qs_bits_to_f32(0xFF800000u);
}
QS_FUNC QS_FORCEINLINE float qs_read_f32_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    const qs_u32 bits = (qs_u32)p[0] | ((qs_u32)p[1] << 8u) | ((qs_u32)p[2] << 16u) | ((qs_u32)p[3] << 24u);
    return qs_bits_to_f32(bits);
}

// Mode-coherent logical warp indexing (one consistent meaning per mode!):
//   - Precise mode (!QS_FAST_MATH): fixed 32-lane logical sub-groups on ALL backends (Wave32 == Wave64),
//     so `if (QS_LANE_ID() == 0u) smem[QS_WARP_ID()] = QS_SIMD_SUM(v)` includes lanes 32..63 on Wave64.
//   - Fast mode (QS_FAST_MATH): full hardware wavefront (`QS_HW_WARP_SIZE`: 32 or 64).
#define QS_SUBGROUP32_LANE() (QS_THREAD_IDX_FLAT() & 31u)
#define QS_SUBGROUP32_ID()   (QS_THREAD_IDX_FLAT() >> 5u)

#if !defined(QS_FAST_MATH)
#define QS_WARP_SIZE         QS_PRECISE_SUBGROUP_SIZE
#define QS_LANE_ID()         QS_SUBGROUP32_LANE()
#define QS_WARP_ID()         QS_SUBGROUP32_ID()
#else
#define QS_WARP_SIZE         QS_HW_WARP_SIZE
#define QS_LANE_ID()         QS_HW_LANE_ID()
#define QS_WARP_ID()         QS_HW_WARP_ID()
#endif

// Opaque 16-bit storage types on ALL backends: raw arithmetic (`x * 2`, `a + b`) fails to compile
// everywhere instead of silently operating on bit patterns on CUDA/HIP.
struct qs_bf16 {
    qs_u16 bits;
};
struct qs_f16 {
    qs_u16 bits;
};
QS_STATIC_ASSERT(sizeof(qs_i16) == 2, "qs_i16 must be 2 bytes");
QS_STATIC_ASSERT(sizeof(qs_u32) == 4, "qs_u32 must be 4 bytes");
QS_STATIC_ASSERT(sizeof(qs_i32) == 4, "qs_i32 must be 4 bytes");
QS_STATIC_ASSERT(sizeof(qs_u64) == 8, "qs_u64 must be 8 bytes");
QS_STATIC_ASSERT(sizeof(qs_i64) == 8, "qs_i64 must be 8 bytes");
QS_STATIC_ASSERT(sizeof(qs_bf16) == 2, "qs_bf16 must be 2 bytes");
QS_STATIC_ASSERT(sizeof(qs_f16) == 2, "qs_f16 must be 2 bytes");

// Portable aligned vector register structs for KGDAG `ValueType.vec` hooks (lanes in {4, 8, 16}).
struct alignas(8) qs_bf16x4 {
    qs_bf16 v[4];
};
struct alignas(16) qs_bf16x8 {
    qs_bf16 v[8];
};
struct alignas(16) qs_f32x4 {
    float v[4];
};
struct alignas(16) qs_u32x4 {
    qs_u32 v[4];
};
struct alignas(16) qs_u8x16 {
    qs_u8 v[16];
};
QS_STATIC_ASSERT(sizeof(qs_bf16x4) == 8u && alignof(qs_bf16x4) == 8u, "qs_bf16x4 layout");
QS_STATIC_ASSERT(sizeof(qs_bf16x8) == 16u && alignof(qs_bf16x8) == 16u, "qs_bf16x8 layout");
QS_STATIC_ASSERT(sizeof(qs_f32x4) == 16u && alignof(qs_f32x4) == 16u, "qs_f32x4 layout");
QS_STATIC_ASSERT(sizeof(qs_u32x4) == 16u && alignof(qs_u32x4) == 16u, "qs_u32x4 layout");
QS_STATIC_ASSERT(sizeof(qs_u8x16) == 16u && alignof(qs_u8x16) == 16u, "qs_u8x16 layout");

// Bit-identical BF16/FP16 conversions across Metal, CUDA, and AMD (RNE + exact quiet-NaN payload).
// Policy (#922 PD9):
//   - `qs_f32_to_bf16_rne` / `qs_f32_to_bf16`: portable software IEEE-754 RNE preserving quiet-NaN payload.
//   - `qs_bf16_from_f32_hw` / `qs_f32_to_nbf16` / `qs_i32_to_nbf16`: native hardware `bfloat(...)` on Metal
//     (FP32 subnormal FTZ + canonical 0x7FC0 NaN on native-BF16 Apple GPUs), falling back to exact RNE elsewhere.
QS_FUNC QS_FORCEINLINE float qs_bf16_to_f32(qs_bf16 v) {
    return qs_bits_to_f32(((qs_u32)v.bits) << 16u);
}
QS_FUNC QS_FORCEINLINE qs_bf16 qs_f32_to_bf16_rne(float v) {
    qs_u32 bits = qs_f32_to_bits(v);
    qs_bf16 out;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        out.bits = (qs_u16)((bits >> 16u) | 0x0040u);
        return out;
    }
    qs_u32 bias = 0x7fffu + ((bits >> 16u) & 1u);
    out.bits = (qs_u16)((bits + bias) >> 16u);
    return out;
}
QS_FUNC QS_FORCEINLINE qs_bf16 qs_f32_to_bf16(float v) { return qs_f32_to_bf16_rne(v); }
QS_FUNC QS_FORCEINLINE qs_bf16 qs_bf16_mul(qs_bf16 a, qs_bf16 b) {
    return qs_f32_to_bf16_rne(qs_bf16_to_f32(a) * qs_bf16_to_f32(b));
}

// Single-owner FP16 -> FP32 conversions (#922 C04):
//   - `qs_f16_bits_to_f32_sw` / `qs_f16_to_f32`: exact bitwise IEEE-754 conversion preserving NaN sign/payload.
//   - `qs_f16_bits_to_f32_hw`: native hardware `half -> float` on Metal (canonicalizes NaN to +qNaN;
//     bit-identical to `_sw` on all 63,488 finite/subnormal/Inf values), falling back to `_sw` elsewhere.
QS_FUNC QS_FORCEINLINE float qs_f16_bits_to_f32_sw(qs_u16 bits) {
    qs_u32 sign = ((qs_u32)(bits & 0x8000u)) << 16u;
    qs_u32 exp  = (bits >> 10u) & 0x1fu;
    qs_u32 mant = bits & 0x03ffu;
    qs_u32 out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 113u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                exp -= 1u;
            }
            mant &= 0x03ffu;
            out = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return qs_bits_to_f32(out);
}
QS_FUNC QS_FORCEINLINE float qs_f16_to_f32(qs_f16 v) {
    return qs_f16_bits_to_f32_sw(v.bits);
}
QS_FUNC QS_FORCEINLINE float qs_f16_bits_to_f32_hw(qs_u16 bits) {
#if defined(__METAL_VERSION__)
    return float(as_type<half>(bits));
#else
    return qs_f16_bits_to_f32_sw(bits);
#endif
}

// Fixed 32-lane butterfly XOR trees: identical summation order on Wave32 AND Wave64!
// On Wave64, XOR with masks {16, 8, 4, 2, 1} keeps lanes [0..31] and [32..63] completely disjoint,
// so each 32-lane sub-group executes the exact same 5-level IEEE-754 tree as Wave32.
QS_FUNC QS_FORCEINLINE float qs_simd32_sum_precise(float v) {
    v = v + QS_SHFL_XOR_F32(v, 16u);
    v = v + QS_SHFL_XOR_F32(v, 8u);
    v = v + QS_SHFL_XOR_F32(v, 4u);
    v = v + QS_SHFL_XOR_F32(v, 2u);
    v = v + QS_SHFL_XOR_F32(v, 1u);
    return v;
}
QS_FUNC QS_FORCEINLINE float qs_simd32_max_precise(float v) {
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 16u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 8u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 4u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 2u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 1u));
    return v;
}

// Single-owner MLX 0.33.0 f32 ordering helpers (`qs_f32_bits_to_order_key`,
// `qs_fmax_mlx_{ge,gt}`, `qs_fmin_mlx_{le,lt}`) are included above from `qs_nonfinite.h`.
// Native f16 bitwise max/min matching MLX binary_ops.h Maximum<half> / Minimum<half>:
// preserves f16 NaN sign and payload without hardware half<->float canonicalization.
QS_FUNC QS_FORCEINLINE bool qs_isnan_f16_bits(qs_u16 u) {
    return (u & 0x7FFFu) > 0x7C00u;
}
QS_FUNC QS_FORCEINLINE qs_u16 qs_f16_bits_to_order_key(qs_u16 u) {
    if ((u & 0x7FFFu) == 0u) return 0x8000u;
    return ((u & 0x8000u) != 0u) ? (qs_u16)(~u) : (qs_u16)(u ^ 0x8000u);
}
QS_FUNC QS_FORCEINLINE qs_u16 qs_fmax_mlx_gt_f16_bits(qs_u16 ua, qs_u16 ub) {
    if (qs_isnan_f16_bits(ua)) return ua;
    if (qs_isnan_f16_bits(ub)) return ub;
    return (qs_f16_bits_to_order_key(ua) > qs_f16_bits_to_order_key(ub)) ? ua : ub;
}
QS_FUNC QS_FORCEINLINE qs_u16 qs_fmin_mlx_lt_f16_bits(qs_u16 ua, qs_u16 ub) {
    if (qs_isnan_f16_bits(ua)) return ua;
    if (qs_isnan_f16_bits(ub)) return ub;
    return (qs_f16_bits_to_order_key(ua) < qs_f16_bits_to_order_key(ub)) ? ua : ub;
}
// Native bf16 bitwise max/min matching Stock MLX 0.33.0 binary_ops.h Maximum<bfloat> /
// Minimum<bfloat>: preserves NaN input bits (`a` first, then `b`) with zero float->bfloat
// fptrunc and selects `b` on == ties (including +-0).
QS_FUNC QS_FORCEINLINE qs_u16 qs_qnan_bf16_bits() {
    return 0x7FC0u;
}
QS_FUNC QS_FORCEINLINE bool qs_isnan_bf16_bits(qs_u16 u) {
    return (u & 0x7FFFu) > 0x7F80u;
}
QS_FUNC QS_FORCEINLINE qs_u16 qs_bf16_bits_to_order_key(qs_u16 u) {
    if ((u & 0x7FFFu) == 0u) return 0x8000u;
    return ((u & 0x8000u) != 0u) ? (qs_u16)(~u) : (qs_u16)(u ^ 0x8000u);
}
QS_FUNC QS_FORCEINLINE qs_u16 qs_fmax_mlx_gt_bf16_bits(qs_u16 ua, qs_u16 ub) {
    if (qs_isnan_bf16_bits(ua)) return ua;
    if (qs_isnan_bf16_bits(ub)) return ub;
    return (qs_bf16_bits_to_order_key(ua) > qs_bf16_bits_to_order_key(ub)) ? ua : ub;
}
QS_FUNC QS_FORCEINLINE qs_u16 qs_fmin_mlx_lt_bf16_bits(qs_u16 ua, qs_u16 ub) {
    if (qs_isnan_bf16_bits(ua)) return ua;
    if (qs_isnan_bf16_bits(ub)) return ub;
    return (qs_bf16_bits_to_order_key(ua) < qs_bf16_bits_to_order_key(ub)) ? ua : ub;
}
#if defined(__METAL_VERSION__)
// Metal native `bfloat` max/min matching Stock MLX 0.33.0 `vv_Maximumbfloat16` / `vv_Minimumbfloat16`:
// under non-fast math (`precise` / `mlx_stock` / `mlx_safe`), emits native `fcmp ogt/olt bfloat` +
// `select bfloat` with zero `fptrunc float to bfloat`, matching Stock MLX bit-for-bit on every GPU
// (both M5 native-BF16 and pre-native-BF16 Paravirtual). Under `QS_FAST_MATH`, falls back to the
// bitwise integer-order helper so `-fno-signed-zeros`/`-ffinite-math-only` cannot fold NaN or +-0.
QS_FUNC QS_FORCEINLINE bfloat qs_fmax_mlx_gt_bf16(bfloat x, bfloat y) {
#if defined(QS_FAST_MATH)
    return as_type<bfloat>(qs_fmax_mlx_gt_bf16_bits(as_type<qs_u16>(x), as_type<qs_u16>(y)));
#else
    return (bool(metal::isnan(x)) | bool(x > y)) ? x : y;
#endif
}
QS_FUNC QS_FORCEINLINE bfloat qs_fmin_mlx_lt_bf16(bfloat x, bfloat y) {
#if defined(QS_FAST_MATH)
    return as_type<bfloat>(qs_fmin_mlx_lt_bf16_bits(as_type<qs_u16>(x), as_type<qs_u16>(y)));
#else
    return (bool(metal::isnan(x)) | bool(x < y)) ? x : y;
#endif
}
#endif
// Canonical bf16 store for float-accumulated MLX ordering ops (reduce max/min, cummax):
// emits literal 0x7FC0 on NaN and bitwise RNE otherwise (zero runtime float->bfloat fptrunc),
// matching Stock MLX 0.33.0's literal 0xR7FC0 across native-BF16 and Paravirtual GPUs.
QS_FUNC QS_FORCEINLINE qs_u16 qs_f32_to_bf16_mlx_qnan_bits(float v) {
    if (qs_isnan_f32(v)) return qs_qnan_bf16_bits();
    return qs_f32_to_bf16_rne(v).bits;
}
// Deterministic 32-lane SIMD max/min (lane 0 output) matching MLX NaN propagation
// and strict lowest-lane-wins ±0 tie-breaking via ascending-stride shuffle-down.
QS_FUNC QS_FORCEINLINE float qs_simd32_max_mlx_f32(float v) {
    v = qs_fmax_mlx_ge(v, QS_SHFL_DOWN_F32(v, 1u));
    v = qs_fmax_mlx_ge(v, QS_SHFL_DOWN_F32(v, 2u));
    v = qs_fmax_mlx_ge(v, QS_SHFL_DOWN_F32(v, 4u));
    v = qs_fmax_mlx_ge(v, QS_SHFL_DOWN_F32(v, 8u));
    v = qs_fmax_mlx_ge(v, QS_SHFL_DOWN_F32(v, 16u));
    return v;
}
QS_FUNC QS_FORCEINLINE float qs_simd32_min_mlx_f32(float v) {
    v = qs_fmin_mlx_le(v, QS_SHFL_DOWN_F32(v, 1u));
    v = qs_fmin_mlx_le(v, QS_SHFL_DOWN_F32(v, 2u));
    v = qs_fmin_mlx_le(v, QS_SHFL_DOWN_F32(v, 4u));
    v = qs_fmin_mlx_le(v, QS_SHFL_DOWN_F32(v, 8u));
    v = qs_fmin_mlx_le(v, QS_SHFL_DOWN_F32(v, 16u));
    return v;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd32_or_u32_precise(qs_u32 v) {
    v = v | QS_SHFL_XOR_U32(v, 16u);
    v = v | QS_SHFL_XOR_U32(v, 8u);
    v = v | QS_SHFL_XOR_U32(v, 4u);
    v = v | QS_SHFL_XOR_U32(v, 2u);
    v = v | QS_SHFL_XOR_U32(v, 1u);
    return v;
}

// Full hardware-wave collectives (for fast mode or wave-wide bitmask ops).
QS_FUNC QS_FORCEINLINE float qs_simd_sum_wave(float v) {
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        v = v + QS_SHFL_XOR_F32(v, mask);
    }
    return v;
}
QS_FUNC QS_FORCEINLINE float qs_simd_max_wave(float v) {
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        v = qs_fmax(v, QS_SHFL_XOR_F32(v, mask));
    }
    return v;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd_or_u32_wave(qs_u32 v) {
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        v = v | QS_SHFL_XOR_U32(v, mask);
    }
    return v;
}

#if !defined(QS_FAST_MATH)
#define QS_SIMD_SUM(v)        qs_simd32_sum_precise(v)
#define QS_SIMD_MAX(v)        qs_simd32_max_precise(v)
#define QS_SIMD_OR_U32(v)     qs_simd32_or_u32_precise(v)
#else
#define QS_SIMD_SUM(v)        qs_simd_sum_wave(v)
#define QS_SIMD_MAX(v)        qs_simd_max_wave(v)
#define QS_SIMD_OR_U32(v)     qs_simd_or_u32_wave(v)
#endif
// Broadcasts lane 0 of the current logical warp (sub-group lane 0 in precise mode; HW lane 0 in fast mode).
#define QS_SIMD_BROADCAST0(v) QS_SHFL_IDX_F32((v), 0u)

#if !defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE float qs_simd_sum_fast(float v) { return QS_SIMD_SUM(v); }
QS_FUNC QS_FORCEINLINE float qs_simd_max_fast(float v) { return QS_SIMD_MAX(v); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd_min_u32_fast(qs_u32 v) {
#if !defined(QS_FAST_MATH)
    qs_u32 o;
    o = QS_SHFL_XOR_U32(v, 16u); v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 8u);  v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 4u);  v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 2u);  v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 1u);  v = (o < v) ? o : v;
    return v;
#else
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        qs_u32 o = QS_SHFL_XOR_U32(v, mask);
        v = (o < v) ? o : v;
    }
    return v;
#endif
}
#endif

QS_FUNC QS_FORCEINLINE qs_bf16 qs_bf16_from_f32_hw(float v) {
#if defined(__METAL_VERSION__)
    qs_bf16 out;
    out.bits = as_type<qs_u16>(bfloat(v));
    return out;
#else
    return qs_f32_to_bf16_rne(v);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_f32_from_bf16_hw(qs_bf16 v) {
#if defined(__METAL_VERSION__)
    return float(as_type<bfloat>(v.bits));
#else
    return qs_bf16_to_f32(v);
#endif
}

// Native Metal `bfloat`/`half` storage aliases for verbatim-AIR portable kernels; opaque `qs_bf16`/`qs_f16` on CUDA/HIP.
#if defined(__METAL_VERSION__)
typedef bfloat qs_native_bf16;
typedef half   qs_native_f16;
QS_FUNC QS_FORCEINLINE float          qs_nbf16_to_f32(qs_native_bf16 v) { return float(v); }
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_f32_to_nbf16(float v)          { return bfloat(v); }
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_i32_to_nbf16(qs_i32 v)         { return bfloat(v); }
QS_FUNC QS_FORCEINLINE qs_bf16        qs_nbf16_to_bf16(qs_native_bf16 v) {
    qs_bf16 out;
    out.bits = as_type<qs_u16>(v);
    return out;
}
#else
typedef qs_bf16 qs_native_bf16;
typedef qs_f16  qs_native_f16;
QS_FUNC QS_FORCEINLINE float          qs_nbf16_to_f32(qs_native_bf16 v)  { return qs_bf16_to_f32(v); }
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_f32_to_nbf16(float v)           { return qs_f32_to_bf16_rne(v); }
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_i32_to_nbf16(qs_i32 v) {
    qs_bf16 out;
    if (v == 0) {
        out.bits = 0u;
        return out;
    }
    const qs_u32 sign = (v < 0) ? 0x8000u : 0u;
    const qs_u32 mag = (v < 0) ? (0u - (qs_u32)v) : (qs_u32)v;
    qs_u32 msb = 31u;
    while (msb > 0u && ((mag >> msb) == 0u)) --msb;
    qs_u32 exp = 127u + msb;
    qs_u32 mant;
    if (msb <= 7u) {
        mant = (mag << (7u - msb)) & 0x7Fu;
    } else {
        const qs_u32 shift = msb - 7u;
        const qs_u32 q = mag >> shift;
        const qs_u32 rem = mag & ((1u << shift) - 1u);
        const qs_u32 half_way = 1u << (shift - 1u);
        qs_u32 rounded = q + ((rem > half_way || (rem == half_way && ((q & 1u) != 0u))) ? 1u : 0u);
        if (rounded == 0x100u) {
            rounded >>= 1u;
            ++exp;
        }
        mant = rounded & 0x7Fu;
    }
    out.bits = (qs_u16)(sign | (exp << 7u) | mant);
    return out;
}
QS_FUNC QS_FORCEINLINE qs_bf16        qs_nbf16_to_bf16(qs_native_bf16 v) { return v; }
#endif

#if !defined(QS_FREESTANDING_NO_TRANSCENDENTALS)
// Single-owner MLX 0.33.0 activation owners (#922 PR 3a, Ruling (a) + PD3b):
//   - Sigmoid (`unary_ops.h:308-313`): `y = 1 / (1 + precise::exp(|x|)); x < 0 ? y : 1 - y`.
//   - SiLU (`activations.py:141-147`): `x * sigmoid(x)` with per-op dtype rounding.
//   - GeGLU / gelu_approx (`activations.py:191-194`): `t = clip(x, -10, 10)`,
//     `u = 1 + tanh(sqrt(2/pi) * (t + 0.044715 * t^3))`, `0.5 * x * u + 0.5 * t * (u - u)`.
// Contraction is disabled inside each MLX owner (`#pragma clang fp contract(off)`) so bits
// never drift when invoked from `mlx_safe` (`-DQS_FP_CONTRACT_ON=1`) vs `precise` units.
QS_FUNC QS_FORCEINLINE float qs_sigmoid_mlx_f32(float x) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    const float tail = 1.0f / (1.0f + qs_exp_precise_f32(qs_fabs(x)));
    return (x < 0.0f) ? tail : (1.0f - tail);
}

QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_sigmoid_mlx_bf16(qs_native_bf16 x) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
#if defined(__METAL_VERSION__)
    const bfloat ax = bfloat(metal::fabs(float(x)));
    const bfloat ex = bfloat(metal::precise::exp(float(ax)));
    const bfloat y = bfloat(1.0f) / (bfloat(1.0f) + ex);
    return (x < bfloat(0.0f)) ? y : (bfloat(1.0f) - y);
#else
    const qs_native_bf16 ax = qs_f32_to_nbf16(qs_fabs(qs_nbf16_to_f32(x)));
    const qs_native_bf16 ex = qs_f32_to_nbf16(qs_exp_precise_f32(qs_nbf16_to_f32(ax)));
    const qs_native_bf16 den = qs_f32_to_nbf16(1.0f + qs_nbf16_to_f32(ex));
    const qs_native_bf16 y = qs_f32_to_nbf16(1.0f / qs_nbf16_to_f32(den));
    return (qs_nbf16_to_f32(x) < 0.0f) ? y : qs_f32_to_nbf16(1.0f - qs_nbf16_to_f32(y));
#endif
}

QS_FUNC QS_FORCEINLINE float qs_silu_mlx_f32(float x) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    return x * qs_sigmoid_mlx_f32(x);
}

QS_FUNC QS_FORCEINLINE float qs_silu_mul_mlx_f32(float g, float u) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    return qs_silu_mlx_f32(g) * u;
}

QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_silu_mlx_bf16(qs_native_bf16 x) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
#if defined(__METAL_VERSION__)
    return x * qs_sigmoid_mlx_bf16(x);
#else
    return qs_bf16_mul(x, qs_sigmoid_mlx_bf16(x));
#endif
}

QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_silu_mul_mlx_bf16(qs_native_bf16 g, qs_native_bf16 u) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
#if defined(__METAL_VERSION__)
    return qs_silu_mlx_bf16(g) * u;
#else
    return qs_bf16_mul(qs_silu_mlx_bf16(g), u);
#endif
}

// Stock MLX 0.33.0 `nn.gelu_approx` in bf16 (`activations.py:191-194`, `qs_mlx_compiled_act.metal`):
// `t = clip(x, -10, 10); t3 = pow(t, 3); u = 1 + tanh(sqrt(2/pi) * (t + 0.044715 * t3));
//  return 0.5 * x * u + 0.5 * t * (u - u)` with per-op bf16 rounding.
// Because every bf16 value `t` has an 8-bit significand, `t^3` has at most 24 significand bits and
// is exact in IEEE-754 float32 (`(tf * tf) * tf`), so `bfloat((tf * tf) * tf)` is 0-ULP bit-identical
// to `bfloat(precise::pow(tf, 3.0f))` / Stock MLX `Power()(t, 3)` across all 65,536 bf16 inputs
// (avoiding both double bf16 rounding and fast-math negative-base `pow` NaNs).
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_gelu_tanh_mlx_bf16(qs_native_bf16 x) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
#if defined(__METAL_VERSION__)
    const bfloat lo = bfloat(-10.0f);
    const bfloat hi = bfloat(10.0f);
    const bfloat t_lo = (x < lo) ? lo : x;
    const bfloat t = (t_lo > hi) ? hi : t_lo;
    const float tf = float(t);
    const bfloat t3 = bfloat((tf * tf) * tf);
    const bfloat k0 = bfloat(0.044715f);
    const bfloat k1 = bfloat(0.7978845608028654f);
    const bfloat inner = k1 * (t + k0 * t3);
    const bfloat u = bfloat(1.0f) + bfloat(metal::precise::tanh(float(inner)));
    return (bfloat(0.5f) * x) * u + (bfloat(0.5f) * t) * (u - u);
#else
    const float xf = qs_nbf16_to_f32(x);
    const qs_native_bf16 t = qs_f32_to_nbf16((xf < -10.0f) ? -10.0f : ((xf > 10.0f) ? 10.0f : xf));
    const float tf = qs_nbf16_to_f32(t);
    const qs_native_bf16 t3 = qs_f32_to_nbf16((tf * tf) * tf);
    const qs_native_bf16 k0 = qs_f32_to_nbf16(0.044715f);
    const qs_native_bf16 k1 = qs_f32_to_nbf16(0.7978845608028654f);
    const qs_native_bf16 c0 = qs_f32_to_nbf16(qs_nbf16_to_f32(t) + qs_nbf16_to_f32(qs_bf16_mul(k0, t3)));
    const qs_native_bf16 inner = qs_bf16_mul(k1, c0);
    const qs_native_bf16 th = qs_f32_to_nbf16(qs_tanh_precise_f32(qs_nbf16_to_f32(inner)));
    const qs_native_bf16 u = qs_f32_to_nbf16(1.0f + qs_nbf16_to_f32(th));
    const qs_native_bf16 half_c = qs_f32_to_nbf16(0.5f);
    const qs_native_bf16 p1 = qs_bf16_mul(qs_bf16_mul(half_c, x), u);
    const qs_native_bf16 du = qs_f32_to_nbf16(qs_nbf16_to_f32(u) - qs_nbf16_to_f32(u));
    const qs_native_bf16 p2 = qs_bf16_mul(qs_bf16_mul(half_c, t), du);
    return qs_f32_to_nbf16(qs_nbf16_to_f32(p1) + qs_nbf16_to_f32(p2));
#endif
}

QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_geglu_mlx_bf16(qs_native_bf16 g, qs_native_bf16 u) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
#if defined(__METAL_VERSION__)
    return qs_gelu_tanh_mlx_bf16(g) * u;
#else
    return qs_bf16_mul(qs_gelu_tanh_mlx_bf16(g), u);
#endif
}

// Single-owner TurboNAX CTRL-pinned activation policies (#922 PD3a: A06 MOE-11, A07 DRF-04, A08 EPI-01).
QS_FUNC QS_FORCEINLINE float qs_sigmoid_turbonax(float x) {
    return 1.0f / (1.0f + qs_exp_f32(-x));
}

QS_FUNC QS_FORCEINLINE float qs_swiglu_turbonax(float g, float u) {
    return (g / (1.0f + qs_exp_f32(-g))) * u;
}

// Single-owner guarded online-softmax rescale & probability helpers (#922 PR 3b: A17/A19).
// Each policy preserves exact `-INFINITY` guard semantics and exp variant (`fast`, `mode`, `exp2`).
QS_FUNC QS_FORCEINLINE float qs_softmax_rescale_zero_fast_f32(float prev_m, float new_m) {
    return (prev_m == qs_neg_inf_f32()) ? 0.0f : qs_fast_exp_f32(prev_m - new_m);
}

QS_FUNC QS_FORCEINLINE float qs_softmax_rescale_zero_mode_f32(float prev_m, float new_m) {
    return (prev_m == qs_neg_inf_f32()) ? 0.0f : qs_exp_f32(prev_m - new_m);
}

QS_FUNC QS_FORCEINLINE float qs_softmax_rescale_zero_exp2_f32(float prev_m, float new_m) {
    return (prev_m == qs_neg_inf_f32()) ? 0.0f : qs_exp2_f32(prev_m - new_m);
}

QS_FUNC QS_FORCEINLINE float qs_softmax_rescale_one_mode_f32(float prev_m, float new_m) {
    return (new_m == qs_neg_inf_f32() || new_m == prev_m) ? 1.0f : qs_exp_f32(prev_m - new_m);
}

QS_FUNC QS_FORCEINLINE float qs_softmax_rescale_tile_fast_f32(float tile_max, float prev_m, float new_m) {
    return (tile_max == qs_neg_inf_f32()) ? 1.0f : qs_fast_exp_f32(prev_m - new_m);
}

QS_FUNC QS_FORCEINLINE float qs_softmax_prob_fast_f32(float score, float max_val) {
    return (score == qs_neg_inf_f32()) ? 0.0f : qs_fast_exp_f32(score - max_val);
}
#endif // !QS_FREESTANDING_NO_TRANSCENDENTALS

// Single-owner symmetric INT8 / INT2 / INT4 RNE quantizers (#922 C05/RC5, C06; #111 / #177):
//   - `qs_round_rne_clamp_i8`: general finite-safe symmetric i8 RNE quantizer (saturates to
//     `[-127, 127]`, maps `NaN -> 0` consistently across Metal, CUDA, and CPU).
//   - `qs_round_rne_clamp_i8_turbonax`: TurboNAX / MOE-11 policy matching Metal `clamp(rint(v), -127, 127)`
//     where `NaN -> -127` (permitted only in CTRL_FIDELITY-backed files).
//   - `qs_quant_rne_u2`: unsigned 2-bit block-quantizer RNE clamp to `[0, 3]` (`NaN -> 0`).
//   - `qs_quant_rne_s4_bias8`: symmetric signed 4-bit block-quantizer RNE clamp to `[-7, 7] + 8` (`[1, 15]`, `NaN -> 8`).
QS_FUNC QS_FORCEINLINE qs_i8 qs_round_rne_clamp_i8(float v) {
    if (qs_isnan_f32(v)) return (qs_i8)0;
    float r = qs_rint_rne(v);
    if (r > 127.0f) return (qs_i8)127;
    if (r < -127.0f) return (qs_i8)(-127);
    return (qs_i8)((int)r);
}

QS_FUNC QS_FORCEINLINE qs_i8 qs_round_rne_clamp_i8_turbonax(float v) {
#if defined(__METAL_VERSION__)
    return (qs_i8)(metal::clamp(metal::rint(v), -127.0f, 127.0f));
#else
    if (qs_isnan_f32(v)) return (qs_i8)(-127);
    return qs_round_rne_clamp_i8(v);
#endif
}

QS_FUNC QS_FORCEINLINE qs_u32 qs_quant_rne_u2(float v) {
#if defined(__METAL_VERSION__)
    return (qs_u32)(metal::clamp(int(metal::rint(v)), 0, 3));
#else
    if (qs_isnan_f32(v)) return 0u;
    float r = qs_rint_rne(v);
    if (r >= 3.0f) return 3u;
    if (r <= 0.0f) return 0u;
    return (qs_u32)((int)r);
#endif
}

QS_FUNC QS_FORCEINLINE qs_u32 qs_quant_rne_s4_bias8(float v) {
#if defined(__METAL_VERSION__)
    return (qs_u32)(metal::clamp(int(metal::rint(v)), -7, 7) + 8);
#else
    if (qs_isnan_f32(v)) return 8u;
    float r = qs_rint_rne(v);
    if (r >= 7.0f) return 15u;
    if (r <= -7.0f) return 1u;
    return (qs_u32)((int)r + 8);
#endif
}

// Single-owner SplitMix64 sign + orthonormal H256 FWHT + served Block-256 INT8 quantization tail.
namespace qs_fwht {

QS_FUNC QS_FORCEINLINE qs_u64 splitmix64_bit(qs_u64 k_global) {
    qs_u64 z = k_global + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return z & 1ull;
}

QS_FUNC QS_FORCEINLINE float splitmix64_sign(qs_u64 k_global) {
    return (splitmix64_bit(k_global) == 0ull) ? 1.0f : -1.0f;
}

QS_FUNC QS_FORCEINLINE qs_u32 splitmix_sign_mask8(qs_u64 k0) {
    qs_u32 mask = 0u;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        if (splitmix64_bit(k0 + (qs_u64)r) != 0ull) mask |= (1u << r);
    }
    return mask;
}

#if defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE void fwht256_in_reg(thread float (&v)[8], qs_u32 lane) {
#else
QS_FUNC QS_FORCEINLINE void fwht256_in_reg(float (&v)[8], qs_u32 lane) {
#endif
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int bit = 1; bit < 256; bit <<= 1) {
        if (bit < 8) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (int r = 0; r < 8; ++r) {
                if ((r & bit) == 0) {
                    const float p0 = v[r];
                    const float q0 = v[r + bit];
                    v[r] = p0 + q0;
                    v[r + bit] = p0 - q0;
                }
            }
        } else {
            const qs_u32 lb = (qs_u32)(bit / 8);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (int r = 0; r < 8; ++r) {
                const float o = QS_SHFL_XOR_F32(v[r], lb);
                v[r] = ((lane & lb) != 0u) ? (o - v[r]) : (v[r] + o);
            }
        }
    }
#if defined(__METAL_VERSION__)
    const float inv_s256 = as_type<float>(0x3D800000u);
#else
    const float inv_s256 = 0.0625f;
#endif
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int r = 0; r < 8; ++r) {
        v[r] *= inv_s256;
    }
}

QS_FUNC QS_FORCEINLINE float qnan_f32() {
#if defined(__METAL_VERSION__)
    return as_type<float>(0x7fc00000u);
#else
    union { qs_u32 u; float f; } c;
    c.u = 0x7fc00000u;
    return c.f;
#endif
}

QS_FUNC QS_FORCEINLINE bool isfinite_f32(float x) {
#if defined(__METAL_VERSION__)
    return metal::isfinite(x);
#else
    union { float f; qs_u32 u; } c;
    c.f = x;
    return (c.u & 0x7f800000u) != 0x7f800000u;
#endif
}

QS_FUNC QS_FORCEINLINE float precise_div_f32(float a, float b) {
#if defined(__METAL_VERSION__)
    return metal::precise::divide(a, b);
#else
    return a / b;
#endif
}

struct Block256QuantScale {
    float sv;
    float inv;
};

#if defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE Block256QuantScale block256_quant_scale(
    const thread float (&v)[8],
    float floor_s,
    bool force_qnan
) {
    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
    const float a = simd_max(t);
    const float sv = force_qnan ? qnan_f32() : metal::max(metal::precise::divide(a, 127.0f), floor_s);
    const float inv = metal::precise::divide(1.0f, sv);
    Block256QuantScale out;
    out.sv = sv;
    out.inv = inv;
    return out;
}
#else
QS_FUNC QS_FORCEINLINE Block256QuantScale block256_quant_scale(
    const float (&v)[8],
    float floor_s,
    bool force_qnan
) {
    float t = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int r = 0; r < 8; ++r) t = qs_fmax(t, qs_fabs(v[r]));
    const float a = qs_simd32_max_precise(t);
    const float sv = force_qnan ? qnan_f32() : qs_fmax(precise_div_f32(a, 127.0f), floor_s);
    const float inv = precise_div_f32(1.0f, sv);
    Block256QuantScale out;
    out.sv = sv;
    out.inv = inv;
    return out;
}
#endif

} // namespace qs_fwht

// Single-owner MLX 0.33.0 ArgMax comparator (#922 K05/K06, PD7, #1190):
// Returns true iff `(cand_v, cand_i)` strictly beats `(best_v, best_i)`:
//   1. Any NaN beats any non-NaN; between two NaNs, strictly lower index wins.
//   2. Among non-NaNs, higher order key wins (`-0.0`, `+0.0`, and f32 subnormals share
//      key `0x80000000u`); on ties, strictly lower index wins.
// Bit-level NaN checks and integer order-key comparison keep semantics identical across
// `precise`, `mlx_safe`, and `fast` and independent of hardware DAZ.
QS_FUNC QS_FORCEINLINE bool qs_argmax_better_mlx(
    float cand_v,
    qs_u32 cand_i,
    float best_v,
    qs_u32 best_i
) {
    const qs_u32 uc = qs_f32_to_bits(cand_v);
    const qs_u32 ub = qs_f32_to_bits(best_v);
    const bool cand_nan = qs_isnan_f32_bits(uc);
    const bool best_nan = qs_isnan_f32_bits(ub);
    if (cand_nan) return !best_nan || (cand_i < best_i);
    if (best_nan) return false;
    const qs_u32 kc = qs_f32_bits_to_order_key(uc);
    const qs_u32 kb = qs_f32_bits_to_order_key(ub);
    return (kc > kb) || ((kc == kb) && (cand_i < best_i));
}

// Single-owner 256-thread shared-memory greedy argmax halving tree (lowest-index tie-breaking,
// exact MLX NaN-first semantics). Shared by `qs_llm_greedy_argmax_{bf16,f32}`,
// `qs_argmax_axis_{f32,bf16}`, `qs_random_categorical`, and fusion `RowArgmaxMapCore`.
#define QS_GREEDY_ARGMAX_REDUCE_TG256(have_, best_v_, best_i_, tid_, tg_val_, tg_idx_) \
    do { \
        (tg_val_)[(tid_)] = (best_v_); \
        (tg_idx_)[(tid_)] = (have_) ? (best_i_) : 0xffffffffu; \
        QS_BARRIER_TG(); \
        for (qs_u32 qs__stride = 128u; qs__stride > 0u; qs__stride >>= 1u) { \
            if ((tid_) < qs__stride) { \
                const qs_u32 qs__i_other = (tg_idx_)[(tid_) + qs__stride]; \
                if (qs__i_other != 0xffffffffu) { \
                    const qs_u32 qs__i_me = (tg_idx_)[(tid_)]; \
                    const float qs__v_other = (tg_val_)[(tid_) + qs__stride]; \
                    const float qs__v_me = (tg_val_)[(tid_)]; \
                    if (qs__i_me == 0xffffffffu || qs_argmax_better_mlx(qs__v_other, qs__i_other, qs__v_me, qs__i_me)) { \
                        (tg_val_)[(tid_)] = qs__v_other; \
                        (tg_idx_)[(tid_)] = qs__i_other; \
                    } \
                } \
            } \
            QS_BARRIER_TG(); \
        } \
    } while (0)

// Single-owner total, associative, commutative partial-argmax order on `(f32 bits, u32 id)` (#207, #922):
//   1. Non-NaN beats every NaN (NaN -> 0; -inf -> 0x007fffff).
//   2. Higher IEEE-754 value wins (`-inf < negative < -0.0 == +0.0 < positive < +inf`),
//      preserving subnormals bit-for-bit.
//   3. Value ties break to lowest `id`, then lowest raw `u32` bit pattern (`+0.0` beats `-0.0`).
QS_FUNC QS_FORCEINLINE qs_u32 qs_argmax_partials_ord(qs_u32 bits) {
    const qs_u32 mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return ((bits & 0x80000000u) != 0u) ? (~bits) : (bits ^ 0x80000000u);
}

QS_FUNC QS_FORCEINLINE bool qs_argmax_partials_beats(
    qs_u32 ord_a,
    qs_u32 id_a,
    qs_u32 bits_a,
    qs_u32 ord_b,
    qs_u32 id_b,
    qs_u32 bits_b
) {
    if (ord_a != ord_b) return ord_a > ord_b;
    if (id_a != id_b) return id_a < id_b;
    return bits_a < bits_b;
}

// Single-owner TurboNAX sampling argmax comparator (#922 K07, SMP-05 / SMP-07):
// Caller filters NaN before comparing; higher value wins, lowest signed index breaks ties.
QS_FUNC QS_FORCEINLINE bool qs_argmax_better_turbonax(
    float cand_v,
    qs_i32 cand_i,
    float best_v,
    qs_i32 best_i
) {
    return (cand_v > best_v) || ((cand_v == best_v) && (cand_i < best_i));
}

// Single-owner 32-lane simdgroup Top-K argmax selection step with strict lowest-index tie break
// (#922 K08/K09: `qs_llm_moe_route_topk_bf16`, `qs_llm_moe_route_topk_bf16_out_bf16`, `MoeRouterCore`).
QS_FUNC QS_FORCEINLINE qs_u32 qs_topk_simd32_pick_min_idx(
    float local_best,
    qs_u32 lane,
    qs_u32 bslot,
    bool have,
    qs_u32 limit
) {
    const float gmax = qs_simd_max_fast(have ? local_best : QS_F32_LOWEST);
    const qs_u32 cand = (have && local_best == gmax) ? (lane + (bslot << 5u)) : 0xffffffffu;
    return qs_min_u32(qs_simd_min_u32_fast(cand), limit - 1u);
}

// Single-owner IEEE-754 order-preserving f32 <-> u32 key bijection.
// Shared by `pr2_sampling_cores.qkh.hpp` (SMP-05) and fusion `RowBoundedTopKMapCore`.
QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_to_ord(float x) {
    if (x == 0.0f) x = 0.0f;
    const qs_u32 u = qs_f32_to_bits(x);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

// Single-owner MLX 0.33.0 float sort key (#922 K01-K03, #1190):
//   - NaN -> 0xFFFFFFFFu (sorts last, stably by index).
//   - -0.0, +0.0, and f32 subnormals -> 0x80000000u (bit-level rule via
//     `qs_f32_bits_to_order_key`, identical across `precise`/`mlx_safe`/`fast`
//     and independent of hardware DAZ).
//   - All other values preserve IEEE-754 ascending order.
QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_sort_key_mlx(float x) {
    const qs_u32 u = qs_f32_to_bits(x);
    if (qs_isnan_f32_bits(u)) return 0xFFFFFFFFu;
    return qs_f32_bits_to_order_key(u);
}

// Single-owner signed i32 -> order-preserving u32 key (#922 K04).
QS_FUNC QS_FORCEINLINE qs_u32 qs_i32_to_ord(qs_i32 v) {
    return ((qs_u32)v) ^ 0x80000000u;
}

QS_FUNC QS_FORCEINLINE float qs_ord_to_f32(qs_u32 o) {
    const qs_u32 u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : (~o);
    return qs_bits_to_f32(u);
}

// Single-owner ring destination slot mapping shared by RingCopyCore (mode 3) and KvRingStore:
// wraps once by `cap` and sets `valid = true` iff the wrapped slot lies in `[0, cap)` (false for `cap <= 0`).
struct QsRingDstPos {
    qs_i32 pos;
    bool valid;
};

QS_FUNC QS_FORCEINLINE QsRingDstPos qs_ring_dst_pos(qs_i32 write_start, qs_u32 m, qs_i32 cap) {
    qs_i32 pos = write_start + (qs_i32)m;
    if (pos >= cap) pos -= cap;
    QsRingDstPos out;
    out.pos = pos;
    out.valid = (pos >= 0 && pos < cap);
    return out;
}

// Single-owner 16x16 HINT4L group-16 lookup table (int8 weights indexed by (m4 << 4) | nibble).
#if defined(__METAL_VERSION__)
QS_UNUSED constant int8_t qs_hint4_lut_g16[256] = {
#else
QS_UNUSED static constexpr qs_i8 qs_hint4_lut_g16[256] = {
#endif
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
};

// Single-owner portable format decode primitives shared by `quickgroup-formats`
// (`qs_formats_decode.qk.hpp`) and `quickgroup-nax-bf16` (`nax_bf16_formats_loaders.qkh.hpp`).
QS_FUNC QS_FORCEINLINE qs_u16 qs_fmt_read_u16_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    return (qs_u16)((qs_u32)p[0] | ((qs_u32)p[1] << 8u));
}

QS_FUNC QS_FORCEINLINE float qs_fmt_f16_bits_to_f32(qs_u16 bits) {
    return qs_f16_bits_to_f32_hw(bits);
}

// Single-owner OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant, no Inf, 0x7F/0xFF=NaN) -> f32.
QS_FUNC QS_FORCEINLINE float qs_fmt_fp8_e4m3_to_f32(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 3u) & 0x0Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        const qs_u32 mag_bits = qs_f32_to_bits((float)mant * 0.001953125f);
        return qs_bits_to_f32(sign | mag_bits);
    }
    return qs_bits_to_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

// Single-owner OCP FP8 E4M3FN encode: exact RNE, finite saturation at 448.0 (no Inf),
// subnormals exact, sign of -0 preserved.
QS_FUNC QS_FORCEINLINE qs_u8 qs_fmt_f32_to_fp8_e4m3(float x) {
    const qs_u32 bits = qs_f32_to_bits(x);
    const qs_u32 sign = (bits >> 24u) & 0x80u;
    const qs_u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (qs_u8)(sign | 0x7Fu); // NaN
    if (mag >= 0x43E00000u) return (qs_u8)(sign | 0x7Eu); // saturate >= 448.0 (incl. Inf)
    if (mag < 0x3C800000u) {
        return (qs_u8)(sign | (qs_u32)qs_rint_rne(qs_fabs(x) * 512.0f));
    }
    const qs_u32 rounded = (mag + 0x7FFFFu + ((mag >> 20u) & 1u)) >> 20u;
    return (qs_u8)(sign | (rounded - 960u));
}

// Single-owner OCP FP8 E5M2 (1 sign, 5 exp bias=15, 2 mant, Inf/NaN) -> f32.
// Bit-exact with `packages/quickformats/src/codecs/float_fp8.zig:decodeFp8E5M2`.
QS_FUNC QS_FORCEINLINE float qs_fmt_fp8_e5m2_to_f32(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 2u) & 0x1Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x03u);
    if (exp == 0x1Fu) {
        if (mant == 0u) return qs_bits_to_f32(sign | 0x7f800000u);
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        const float s = (sign != 0u) ? -1.0f : 1.0f;
        return s * ((float)mant * qs_bits_to_f32(0x37800000u)); // 2^-16
    }
    const qs_u32 f32_exp = (exp + 112u) << 23u;
    return qs_bits_to_f32(sign | f32_exp | (mant << 21u));
}

// Single-owner OCP FP4 E2M1 (bit 3 = sign, bits 0..2 = {0, 0.5, 1, 1.5, 2, 3, 4, 6}) -> f32.
// Preserves -0.0 for code 0x8; matches MLX fp4.h and quickformats `ocp_mx.E2M1_LUT`.
QS_FUNC QS_FORCEINLINE float qs_fmt_e2m1_to_f32(qs_u8 nib) {
#if defined(__METAL_VERSION__)
    const float v = float(as_type<half>(ushort((nib & 0x7u) << 9))) * 16384.0f;
    return (nib & 0x8u) ? -v : v;
#else
    const qs_u32 sign = ((qs_u32)(nib & 0x08u)) << 28u;
    const qs_u32 m = (qs_u32)(nib & 0x07u);
    qs_u32 mag_bits = 0x00000000u;
    switch (m) {
        case 0u: mag_bits = 0x00000000u; break; // 0.0
        case 1u: mag_bits = 0x3f000000u; break; // 0.5
        case 2u: mag_bits = 0x3f800000u; break; // 1.0
        case 3u: mag_bits = 0x3fc00000u; break; // 1.5
        case 4u: mag_bits = 0x40000000u; break; // 2.0
        case 5u: mag_bits = 0x40400000u; break; // 3.0
        case 6u: mag_bits = 0x40800000u; break; // 4.0
        default: mag_bits = 0x40c00000u; break; // 6.0
    }
    return qs_bits_to_f32(sign | mag_bits);
#endif
}

// Single-owner OCP FP4 E2M1 encode: exact RNE (ties to even code index), -0.0 -> 0x8,
// any NaN -> 0x7 (matches MLX fp4.h:7-34 and quickformats `ocp_mx.encodeE2M1`).
// Uses integer magnitude comparisons so behavior is bit-identical across precise, mlx_safe, and fast.
QS_FUNC QS_FORCEINLINE qs_u8 qs_fmt_f32_to_e2m1(float x) {
    const qs_u32 bits = qs_f32_to_bits(x);
    const qs_u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0x7u;
    const qs_u32 sign = (bits >> 28u) & 0x8u;
    qs_u32 code;
    if (mag <= 0x3E800000u) {        // <= 0.25f
        code = 0u;
    } else if (mag < 0x3F400000u) {  // < 0.75f
        code = 1u;
    } else if (mag <= 0x3FA00000u) { // <= 1.25f
        code = 2u;
    } else if (mag < 0x3FE00000u) {  // < 1.75f
        code = 3u;
    } else if (mag <= 0x40200000u) { // <= 2.5f
        code = 4u;
    } else if (mag < 0x40600000u) {  // < 3.5f
        code = 5u;
    } else if (mag <= 0x40A00000u) { // <= 5.0f
        code = 6u;
    } else {
        code = 7u;
    }
    return (qs_u8)(sign | code);
}

// Single-owner UE8M0 scale decode: exact MLX convention
// (`0 -> 2^-127 [0x00400000]`, `255 -> +qNaN [0x7FC00000]`, else `e << 23`).
// On Metal GPU FP32 ALUs, multiplying by `e8m0 == 0` flushes to +-0.0 via hardware DAZ/FTZ,
// matching stock MLX 0.33.0 and the CPU parity twin (`ftzMulF32(decodeE8M0(e), v)`).
QS_FUNC QS_FORCEINLINE float qs_fmt_e8m0_to_f32(qs_u8 e8m0) {
    const qs_u32 e = (qs_u32)e8m0;
    return qs_bits_to_f32(e == 0u ? 0x00400000u : (e == 0xFFu ? 0x7FC00000u : (e << 23u)));
}

// Single-owner UE8M0 scale selection (`ceil(log2(raw)) + 127` clamped to `[0..254]`,
// non-finite -> `0xFF`, `raw <= 0` -> `0x00`). Matches MLX `fp8.h` `mx_scale_round_up`
// and quickformats `common.chooseE8M0`.
QS_FUNC QS_FORCEINLINE qs_u8 qs_fmt_choose_e8m0(float raw) {
    const qs_u32 bits = qs_f32_to_bits(raw);
    const qs_u32 mag = bits & 0x7FFFFFFFu;
    if (mag >= 0x7F800000u) return 0xFFu; // NaN or +-Inf
    if ((bits & 0x80000000u) != 0u || mag == 0u) return 0u; // <= 0.0f
    if (mag >= 0x7F000000u) return 254u; // >= 2^127 (finite)
    if (mag < 0x00800000u) {
        return (mag <= 0x00400000u) ? 0u : 1u;
    }
    const qs_u32 e = mag >> 23u;
    const qs_u32 m = mag & 0x007FFFFFu;
    if (m == 0u) return (qs_u8)e;
    return (qs_u8)((e + 1u < 254u) ? (e + 1u) : 254u);
}

// Exact division `v / 2^(exp_u8 - 127)` without subnormal flushing across `exp_u8 in [0..254]`.
QS_FUNC QS_FORCEINLINE float qs_fmt_div_by_e8m0(float v, qs_u8 exp_u8) {
    if (exp_u8 == 0xFFu) return qs_bits_to_f32(0x7FC00000u);
    if (exp_u8 == 0u) {
        return v * qs_bits_to_f32(254u << 23u); // * 2^+127
    }
    if (exp_u8 == 254u) {
        return (v * qs_bits_to_f32(1u << 23u)) * 0.5f; // * 2^-126 * 0.5 = * 2^-127
    }
    return v * qs_bits_to_f32((254u - (qs_u32)exp_u8) << 23u);
}

// Single-owner OCP MXFP4 scaled nibble decoder (E2M1 * UE8M0).
QS_FUNC QS_FORCEINLINE float qs_fmt_mxfp4_scale_nib_f32(qs_u8 nib, qs_u8 e8m0) {
    return qs_fmt_e2m1_to_f32(nib) * qs_fmt_e8m0_to_f32(e8m0);
}

// Single-owner OCP MXFP4 17-byte block element decoder (16B interleaved nibbles + u8 e8m0 at [16]).
QS_FUNC QS_FORCEINLINE float qs_fmt_mxfp4_elem_to_f32(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    qs_u32 elem_in_blk
) {
    const qs_u8 packed = blk_ptr[elem_in_blk >> 1u];
    const qs_u8 nib = ((elem_in_blk & 1u) == 0u) ? (qs_u8)(packed & 0x0Fu) : (qs_u8)((packed >> 4u) & 0x0Fu);
    return qs_fmt_mxfp4_scale_nib_f32(nib, blk_ptr[16u]);
}

// Single-owner NAX INT8 MXFP4 inline scale-fold decoder (`4 * 0.5 * 2^(e8m0-127) = 2^(e8m0-126)`),
// paired with `sx = x_scale * 0.25f`:
// - `e8m0 == 0`      -> `0.0f` (matches Metal FP32 DAZ/FTZ and stock MLX 0.33.0)
// - `e8m0 in 1..253` -> `2^(e8m0 - 126)` (normal, exact)
// - `e8m0 == 254`    -> refused at weight admission (#922 PD5); `(254+1)<<23 = 0x7F800000` (`+inf`)
// - `e8m0 == 255`    -> `+qNaN` (`0x7fc00000u`)
// Two-select branchless form: `(254u + 1u) << 23u` already yields `+inf` (`0x7F800000u`), avoiding
// a 3-way switch in LLVM AIR inside the NAX INT8 GEMV inner loop.
QS_FUNC QS_FORCEINLINE float qs_fmt_mxfp4_e8m0_to_sw_x4(qs_u8 e8m0) {
    const qs_u32 normal = ((qs_u32)e8m0 + 1u) << 23u;
    const qs_u32 bits = (e8m0 == 0u) ? 0x00000000u
                      : ((e8m0 == 255u) ? 0x7FC00000u : normal);
    return qs_bits_to_f32(bits);
}

#if defined(__METAL_VERSION__)
// Metal pairwise E2M1 decode of nibbles `j` and `j+4` of `w`, scaled by 2^-14.
QS_FUNC QS_FORCEINLINE float2 qs_fmt_e2m1x2_x2m14(qs_u32 w, int j) {
    const qs_u32 v = w >> (4 * j);
    return float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12)));
}

// Metal pairwise OCP FP8 E4M3FN decode from bits [7:0] and [23:16] of `w`, each scaled by 2^-8.
QS_FUNC QS_FORCEINLINE half2 qs_fmt_fp8_e4m3x2_to_half2_x2m8(qs_u32 w) {
    const qs_u32 v = w & 0x007F007Fu;
    return as_type<half2>((v << 7) | (((v + 0x00010001u) & 0x00800080u) << 7) | ((w & 0x00800080u) << 8));
}

// Metal 4-lane OCP FP8 E4M3FN decode from little-endian uint32 `w` into float4.
QS_FUNC QS_FORCEINLINE float4 qs_fmt_fp8_e4m3x4_to_f32x4(qs_u32 w) {
    const half2 p02 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w);
    const half2 p13 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w >> 8);
    return float4(float(p02.x), float(p13.x), float(p02.y), float(p13.y)) * 256.0f;
}

#if __METAL_VERSION__ >= 310
// Metal 16-byte OCP MXFP8 (E4M3FN x UE8M0) -> 2 x uint4 (16 x bfloat16) threadgroup unpacker.
// Folds the 2^8 E4M3 bias directly into the E8M0 power-of-two exponent when 0 < s_code < 247
// (bit-exact for every normal scale in [2^-126, 2^119]); falls back to `qs_fmt_e8m0_to_f32` for
// s_code == 0 (DAZ flush to +-0 matching Stock MLX) and s_code >= 247 / NaN.
QS_FUNC QS_FORCEINLINE void qs_fmt_fp8_e4m3x16_e8m0_to_sm(
    threadgroup uint4* dst_u4,
    const device uchar* w_ptr,
    uint s_code,
    bool valid_n,
    bool al4
) {
    if (valid_n) {
        uint w0, w1, w2, w3;
        if ((reinterpret_cast<ulong>(w_ptr) & 15ul) == 0ul) {
            const uint4 wv = *reinterpret_cast<const device uint4*>(w_ptr);
            w0 = wv.x;
            w1 = wv.y;
            w2 = wv.z;
            w3 = wv.w;
        } else if ((reinterpret_cast<ulong>(w_ptr) & 7ul) == 0ul) {
            const uint2 wv0 = *reinterpret_cast<const device uint2*>(w_ptr);
            const uint2 wv1 = *reinterpret_cast<const device uint2*>(w_ptr + 8u);
            w0 = wv0.x;
            w1 = wv0.y;
            w2 = wv1.x;
            w3 = wv1.y;
        } else if (al4) {
            const device uint* wp = reinterpret_cast<const device uint*>(w_ptr);
            w0 = wp[0];
            w1 = wp[1];
            w2 = wp[2];
            w3 = wp[3];
        } else {
            w0 = (uint)w_ptr[0] | ((uint)w_ptr[1] << 8u) | ((uint)w_ptr[2] << 16u) | ((uint)w_ptr[3] << 24u);
            w1 = (uint)w_ptr[4] | ((uint)w_ptr[5] << 8u) | ((uint)w_ptr[6] << 16u) | ((uint)w_ptr[7] << 24u);
            w2 = (uint)w_ptr[8] | ((uint)w_ptr[9] << 8u) | ((uint)w_ptr[10] << 16u) | ((uint)w_ptr[11] << 24u);
            w3 = (uint)w_ptr[12] | ((uint)w_ptr[13] << 8u) | ((uint)w_ptr[14] << 16u) | ((uint)w_ptr[15] << 24u);
        }
        if (s_code > 0u && s_code < 247u) {
            const float sc256 = qs_fmt_e8m0_to_f32(qs_u8(s_code + 8u));
            const half2 p02_0 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w0);
            const half2 p13_0 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w0 >> 8);
            const half2 p02_1 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w1);
            const half2 p13_1 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w1 >> 8);
            const half2 p02_2 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w2);
            const half2 p13_2 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w2 >> 8);
            const half2 p02_3 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w3);
            const half2 p13_3 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w3 >> 8);
            const vec<bfloat, 4> b0 = vec<bfloat, 4>(float4(float(p02_0.x), float(p13_0.x), float(p02_0.y), float(p13_0.y)) * sc256);
            const vec<bfloat, 4> b1 = vec<bfloat, 4>(float4(float(p02_1.x), float(p13_1.x), float(p02_1.y), float(p13_1.y)) * sc256);
            const vec<bfloat, 4> b2 = vec<bfloat, 4>(float4(float(p02_2.x), float(p13_2.x), float(p02_2.y), float(p13_2.y)) * sc256);
            const vec<bfloat, 4> b3 = vec<bfloat, 4>(float4(float(p02_3.x), float(p13_3.x), float(p02_3.y), float(p13_3.y)) * sc256);
            dst_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            dst_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
        } else {
            const float sc = qs_fmt_e8m0_to_f32(qs_u8(s_code));
            const vec<bfloat, 4> b0 = vec<bfloat, 4>(qs_fmt_fp8_e4m3x4_to_f32x4(w0) * sc);
            const vec<bfloat, 4> b1 = vec<bfloat, 4>(qs_fmt_fp8_e4m3x4_to_f32x4(w1) * sc);
            const vec<bfloat, 4> b2 = vec<bfloat, 4>(qs_fmt_fp8_e4m3x4_to_f32x4(w2) * sc);
            const vec<bfloat, 4> b3 = vec<bfloat, 4>(qs_fmt_fp8_e4m3x4_to_f32x4(w3) * sc);
            dst_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            dst_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
        }
    } else {
        dst_u4[0] = uint4(0u);
        dst_u4[1] = uint4(0u);
    }
}
#endif
#endif

// Single-owner GGUF Q4_0 (18-byte block: f16 d + 16B split-half nibbles) decode primitives.
struct QsGgufQ40Pair {
    float lo;
    float hi;
};

QS_FUNC QS_FORCEINLINE float qs_gguf_q4_0_read_scale(QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr) {
    return qs_fmt_f16_bits_to_f32(qs_fmt_read_u16_le(blk_ptr));
}

QS_FUNC QS_FORCEINLINE QsGgufQ40Pair qs_gguf_q4_0_decode_pair(qs_u8 packed, float d) {
    const qs_i32 q_lo = (qs_i32)(packed & 0x0Fu) - 8;
    const qs_i32 q_hi = (qs_i32)((packed >> 4u) & 0x0Fu) - 8;
    QsGgufQ40Pair out;
    out.lo = (float)q_lo * d;
    out.hi = (float)q_hi * d;
    return out;
}

QS_FUNC QS_FORCEINLINE float qs_gguf_q4_0_decode_elem(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    qs_u32 elem_in_blk
) {
    const float d = qs_gguf_q4_0_read_scale(blk_ptr);
    const QsGgufQ40Pair pair = qs_gguf_q4_0_decode_pair(blk_ptr[2u + (elem_in_blk & 15u)], d);
    return (elem_in_blk < 16u) ? pair.lo : pair.hi;
}

// Single-owner GGUF Q8_0 (34-byte block: f16 d + 32B signed i8) decode primitives.
QS_FUNC QS_FORCEINLINE float qs_gguf_q8_0_read_scale(QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr) {
    return qs_fmt_f16_bits_to_f32(qs_fmt_read_u16_le(blk_ptr));
}

QS_FUNC QS_FORCEINLINE float qs_gguf_q8_0_decode_val(qs_i8 q, float d) {
    return (float)q * d;
}

QS_FUNC QS_FORCEINLINE float qs_gguf_q8_0_decode_elem(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    qs_u32 elem_in_blk
) {
    const float d = qs_gguf_q8_0_read_scale(blk_ptr);
    return qs_gguf_q8_0_decode_val((qs_i8)blk_ptr[2u + elem_in_blk], d);
}

// Single-owner MLX affine bitstream unpack & scalar/vector dequant primitives (#922 PR 1b).
// Matches MLX contiguous LSB-first packing for bits in {2, 3, 4, 5, 6, 8}; for 2, 4, 8 a code
// never crosses a 32-bit word boundary.
QS_FUNC QS_FORCEINLINE qs_u32 qs_affine_unpack_bits(
    QS_GLOBAL_CONST_PTR(qs_u32) w_row,
    qs_u32 k,
    qs_u32 bits,
    qs_u32 mask
) {
    const qs_u32 bit_pos = k * bits;
    const qs_u32 word_idx = bit_pos >> 5u;
    const qs_u32 bit_off = bit_pos & 31u;
    qs_u32 q = (w_row[word_idx] >> bit_off) & mask;
    if (bit_off + bits > 32u) {
        q |= (w_row[word_idx + 1u] << (32u - bit_off)) & mask;
    }
    return q;
}

// MLX affine scalar dequant: `scale * float(q) + bias` (follows the unit's FP_CONTRACT policy:
// separate mul+add in precise units, contractable in `QS_FP_CONTRACT_ON` units).
QS_FUNC QS_FORCEINLINE float qs_affine_dequant_f32(qs_u32 q, float scale, float bias) {
    return scale * (float)q + bias;
}

#if defined(__METAL_VERSION__)
// Unpacks 8 LSB-first 4-bit unsigned codes from `uv` into two exact `float4` vectors via fp16 bias trick.
QS_FUNC QS_FORCEINLINE void qs_affine_u32_q4_to_f32x4x2(
    qs_u32 uv,
    thread float4& q0,
    thread float4& q1
) {
    const ushort4 q_mask = ushort4(0x6400u);
    const half4 q_bias = half4(1024.0h);
    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
    q0 = float4(as_type<half4>(nl | q_mask) - q_bias);
    q1 = float4(as_type<half4>(nh | q_mask) - q_bias);
}

// Unpacks 16 LSB-first 2-bit unsigned codes from `uv` into four exact `half4` vectors via fp16 bias trick.
QS_FUNC QS_FORCEINLINE void qs_affine_u32_q2_to_half4x4(
    qs_u32 uv,
    thread half4& w0,
    thread half4& w1,
    thread half4& w2,
    thread half4& w3
) {
    const ushort4 q_mask = ushort4(0x6400u);
    const half4 q_bias = half4(1024.0h);
    const ushort4 n0 = ushort4(uv,       uv >>  2, uv >>  4, uv >>  6) & ushort4(3u);
    const ushort4 n1 = ushort4(uv >>  8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
    const ushort4 n2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
    const ushort4 n3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
    w0 = as_type<half4>(n0 | q_mask) - q_bias;
    w1 = as_type<half4>(n1 | q_mask) - q_bias;
    w2 = as_type<half4>(n2 | q_mask) - q_bias;
    w3 = as_type<half4>(n3 | q_mask) - q_bias;
}

// Unpacks 8 unsigned 8-bit codes from `(w0, w1)` into two exact `float4` vectors via fp16 bias trick.
QS_FUNC QS_FORCEINLINE void qs_affine_u32x2_q8_to_f32x4x2(
    qs_u32 w0,
    qs_u32 w1,
    thread float4& q0,
    thread float4& q1
) {
    const ushort4 q_mask = ushort4(0x6400u);
    const half4 q_bias = half4(1024.0h);
    const uchar4 c0 = as_type<uchar4>(w0);
    const uchar4 c1 = as_type<uchar4>(w1);
    q0 = float4(as_type<half4>(ushort4(c0) | q_mask) - q_bias);
    q1 = float4(as_type<half4>(ushort4(c1) | q_mask) - q_bias);
}

#if __METAL_VERSION__ >= 310
// Dequantizes 8 packed 4-bit MLX affine weights into 8 packed bfloat16 values (`uint4`).
QS_FUNC QS_FORCEINLINE uint4 qs_affine_q4_u32_to_bf16_u4(qs_u32 uv, float ws, float wb) {
    float4 q0, q1;
    qs_affine_u32_q4_to_f32x4x2(uv, q0, q1);
    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
    return uint4(as_type<uint2>(b0), as_type<uint2>(b1));
}

// Dequantizes 8 packed 8-bit MLX affine weights into 8 packed bfloat16 values (`uint4`).
QS_FUNC QS_FORCEINLINE uint4 qs_affine_q8_u32x2_to_bf16_u4(qs_u32 w0, qs_u32 w1, float ws, float wb) {
    float4 q0, q1;
    qs_affine_u32x2_q8_to_f32x4x2(w0, w1, q0, q1);
    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(q0, ws, wb));
    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(q1, ws, wb));
    return uint4(as_type<uint2>(b0), as_type<uint2>(b1));
}

// Dequantizes 16 packed 2-bit MLX affine weights into 16 packed bfloat16 values (`out0`, `out1`).
QS_FUNC QS_FORCEINLINE void qs_affine_q2_u32_to_bf16_u4x2(
    qs_u32 uv,
    float ws,
    float wb,
    thread uint4& out0,
    thread uint4& out1
) {
    half4 h0, h1, h2, h3;
    qs_affine_u32_q2_to_half4x4(uv, h0, h1, h2, h3);
    const vec<bfloat, 4> b0 = vec<bfloat, 4>(metal::fma(float4(h0), ws, wb));
    const vec<bfloat, 4> b1 = vec<bfloat, 4>(metal::fma(float4(h1), ws, wb));
    const vec<bfloat, 4> b2 = vec<bfloat, 4>(metal::fma(float4(h2), ws, wb));
    const vec<bfloat, 4> b3 = vec<bfloat, 4>(metal::fma(float4(h3), ws, wb));
    out0 = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
    out1 = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
}

// Single-owner packed-page affine KV dequant element (`D23`): `bfloat(float((w >> (u * bits)) & mask) * s + b)`.
QS_FUNC QS_FORCEINLINE bfloat qs_affine_kv_dequant_bf16(
    qs_u32 packed_word,
    qs_u32 lane_in_word,
    qs_u32 bits,
    qs_u32 mask_bits,
    float scale,
    float bias
) {
    const qs_u32 q = (packed_word >> (lane_in_word * bits)) & mask_bits;
    return bfloat(qs_affine_dequant_f32(q, scale, bias));
}
#endif
#endif

// Single-owner int8 per-channel attention dequant (`D24`): `float(q) * scale + mean`.
QS_FUNC QS_FORCEINLINE float qs_int8_per_channel_dequant_f32(qs_i8 q, float scale, float mean) {
    return (float)q * scale + mean;
}

// Single-owner HINT8_H256 packed block inline scale reader (`D25`): reads the 4-byte f32 scale
// stored at byte offset 256 of a 260-byte HINT8_H256 block.
QS_FUNC QS_FORCEINLINE float qs_hint8_h256_read_scale(QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr) {
    return *reinterpret_cast<QS_GLOBAL_CONST_PTR(float)>(blk_ptr + 256u);
}

// Single-owner GGUF Q4_K (144-byte super-block: f16 d, f16 dmin, 12B packed 6-bit scales/mins, 128B nibbles).
struct QsGgufQ4KHeader {
    float d;
    float dmin;
    qs_u32 w0;
    qs_u32 w1;
    qs_u32 w2;
};

struct QsGgufQ4KChunkScales {
    float s0;
    float m0;
    float s1;
    float m1;
};

struct QsGgufQ4KPair {
    float lo;
    float hi;
};

QS_FUNC QS_FORCEINLINE QsGgufQ4KHeader qs_gguf_q4_k_read_header(QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr) {
    QS_GLOBAL_CONST_PTR(qs_u32) hdr = (QS_GLOBAL_CONST_PTR(qs_u32))blk_ptr;
    const qs_u32 dd = hdr[0];
    const qs_u32 w0 = hdr[1];
    const qs_u32 w1 = hdr[2];
    const qs_u32 w2 = hdr[3];
    QsGgufQ4KHeader out;
    out.d = qs_fmt_f16_bits_to_f32((qs_u16)(dd & 0xFFFFu));
    out.dmin = qs_fmt_f16_bits_to_f32((qs_u16)(dd >> 16u));
    out.w0 = w0;
    out.w1 = w1;
    out.w2 = w2;
    return out;
}

QS_FUNC QS_FORCEINLINE QsGgufQ4KChunkScales qs_gguf_q4_k_chunk_scales_lo(QsGgufQ4KHeader h, qs_u32 c) {
    const qs_u32 sh0 = (c * 2u) * 8u;
    const qs_u32 sh1 = sh0 + 8u;
    QsGgufQ4KChunkScales out;
    out.s0 = h.d * (float)((h.w0 >> sh0) & 63u);
    out.m0 = h.dmin * (float)((h.w1 >> sh0) & 63u);
    out.s1 = h.d * (float)((h.w0 >> sh1) & 63u);
    out.m1 = h.dmin * (float)((h.w1 >> sh1) & 63u);
    return out;
}

QS_FUNC QS_FORCEINLINE QsGgufQ4KChunkScales qs_gguf_q4_k_chunk_scales_hi(QsGgufQ4KHeader h, qs_u32 c) {
    const qs_u32 sh0 = (c * 2u) * 8u;
    const qs_u32 sh1 = sh0 + 8u;
    const qs_u32 b2_0 = (h.w2 >> sh0) & 0xFFu;
    const qs_u32 b2_1 = (h.w2 >> sh1) & 0xFFu;
    const qs_u32 sc0 = (b2_0 & 0x0Fu) | (((h.w0 >> (sh0 + 6u)) & 0x03u) << 4u);
    const qs_u32 mn0 = (b2_0 >> 4u) | (((h.w1 >> (sh0 + 6u)) & 0x03u) << 4u);
    const qs_u32 sc1 = (b2_1 & 0x0Fu) | (((h.w0 >> (sh1 + 6u)) & 0x03u) << 4u);
    const qs_u32 mn1 = (b2_1 >> 4u) | (((h.w1 >> (sh1 + 6u)) & 0x03u) << 4u);
    QsGgufQ4KChunkScales out;
    out.s0 = h.d * (float)sc0;
    out.m0 = h.dmin * (float)mn0;
    out.s1 = h.d * (float)sc1;
    out.m1 = h.dmin * (float)mn1;
    return out;
}

QS_FUNC QS_FORCEINLINE QsGgufQ4KPair qs_gguf_q4_k_decode_pair(qs_u8 qbyte, QsGgufQ4KChunkScales sm) {
    QsGgufQ4KPair out;
    out.lo = sm.s0 * (float)(qbyte & 0x0Fu) - sm.m0;
    out.hi = sm.s1 * (float)((qbyte >> 4u) & 0x0Fu) - sm.m1;
    return out;
}

// Single-owner Q8_1 F32 activation quantization thresholds and helpers (#1120 / #922).
// Agreed normal input range (bit-exact with ROCm/plasm pf_quant_q8_1 when all lanes are finite
// normal or zero, i.e. no subnormal/NaN/Inf lanes):
//   amax in [QS_Q8_1_F32_MIN_NORMAL_AMAX_BITS, QS_Q8_1_F32_MAX_FINITE_SUM_AMAX_BITS]
//         = [0x1.fc0002p-120f (~1.4928779e-36), 0x1.fffffep+122f (~1.0633823e+37)].
//   Note on 0x03FE0001 vs 0x03FE0000 (127 * 2^-126): because inv_127 (0x3C010204) rounds down
//   by 4 * 2^-30 relative to 1/127, 0x03FE0000 * inv_127 is strictly < 2^-126 before rounding
//   and triggers before-rounding FTZ to 0 on Apple GPU ALUs. 0x03FE0001 is the smallest f32
//   whose unrounded product amax * inv_127 >= 2^-126 (strictly normal before rounding everywhere).
// Outside-range policy (identical across Metal FTZ/DAZ, CUDA IEEE, AMD HIP IEEE, and CPU IEEE):
//   - Non-finite and FP32 subnormal lanes (|x| < 2^-126) sanitize to +0.0f via integer bit checks
//     (documented deviation from IEEE pf_quant_q8_1, like NaN/Inf, required for Metal DAZ parity).
//   - Lower underflow (amax < 0x1.fc0002p-120f): canonical zero block { d = 0, inv = 0, s = 0, qs = 0 }.
//   - Upper reciprocal subnormal range (2^126 < amax <= FLT_MAX): exact power-of-two rescaling
//     inv = (1.0f / (amax * 2^-8)) * (127.0f * 2^-8) keeps divisor, reciprocal, and inv normal.
//   - Block sum field: s = clamp(d * sum(qs), -FLT_MAX, FLT_MAX) (identity for amax <= 0x1.fffffep+122f).
#define QS_Q8_1_F32_INV_127_BITS             0x3C010204u // 0x1.020408p-7f = 1.0f / 127.0f
#define QS_Q8_1_F32_MIN_NORMAL_AMAX_BITS     0x03FE0001u // 0x1.fc0002p-120f: min amax with unrounded d >= 2^-126
#define QS_Q8_1_F32_MAX_FINITE_SUM_AMAX_BITS 0x7CFFFFFFu // 0x1.fffffep+122f: max amax with d*4064 <= FLT_MAX
#define QS_Q8_1_F32_INV_SCALE_THRESH_BITS    0x7E800000u // 0x1.0p+126f = 2^126: max amax with normal 1/amax

struct QsQ8_1F32Scale {
    float d;
    float inv;
};

QS_FUNC QS_FORCEINLINE float qs_q8_1_f32_sanitize_lane(float x) {
    const qs_u32 abs_bits = qs_f32_to_bits(x) & 0x7fffffffu;
    if (abs_bits < 0x00800000u || abs_bits >= 0x7f800000u) return 0.0f;
    return x;
}

QS_FUNC QS_FORCEINLINE QsQ8_1F32Scale qs_q8_1_f32_compute_scale(float amax) {
    QsQ8_1F32Scale out;
    const qs_u32 amax_bits = qs_f32_to_bits(amax);
    if ((amax_bits & 0x80000000u) != 0u ||
        amax_bits < QS_Q8_1_F32_MIN_NORMAL_AMAX_BITS ||
        amax_bits >= 0x7f800000u) {
        out.d = 0.0f;
        out.inv = 0.0f;
        return out;
    }
    const float inv_127 = qs_bits_to_f32(QS_Q8_1_F32_INV_127_BITS);
    out.d = amax * inv_127;
    if (amax_bits <= QS_Q8_1_F32_INV_SCALE_THRESH_BITS) {
        out.inv = qs_fwht::precise_div_f32(1.0f, amax) * 127.0f;
    } else {
        const float pow2_m8 = qs_bits_to_f32(0x3B800000u); // 2^-8
        const float c127_m8 = qs_bits_to_f32(0x3EFE0000u); // 127 * 2^-8
        out.inv = qs_fwht::precise_div_f32(1.0f, amax * pow2_m8) * c127_m8;
    }
    return out;
}

QS_FUNC QS_FORCEINLINE float qs_q8_1_f32_compute_sum(float d, float sum_q) {
    const float flt_max = qs_bits_to_f32(0x7f7fffffu);
    return qs_clamp_f32(d * sum_q, -flt_max, flt_max);
}

// Single-owner threadgroup shared-memory float reductions with barrier-safe broadcast.
// Precondition: `n` is a power of two >= 2, `lane < n`, and every thread in the threadgroup
// reaches the call (including all sub-groups when `smem` is sliced per 32-lane sub-group).
// The trailing `QS_BARRIER_TG()` guarantees every wave has read `smem[0]` before any caller
// can overwrite `smem` (prevents multi-wave WAW/WAR races across shared scratch reuse).
//
// `*_last_use` variants keep the initial write-sync barrier and every tree-step barrier, and
// omit ONLY the trailing post-read broadcast barrier. They are safe ONLY when no thread writes
// the same shared array again after the call without an intervening `QS_BARRIER_TG()` in the
// caller. Default callers must use the unsuffixed safe helpers.
QS_FUNC QS_FORCEINLINE float qs_tg_reduce_sum_f32_last_use(
    QS_SHARED_PTR(float) smem,
    qs_u32 lane,
    qs_u32 n,
    float val
) {
    smem[lane] = val;
    QS_BARRIER_TG();
    for (qs_u32 off = n >> 1u; off > 0u; off >>= 1u) {
        if (lane < off) smem[lane] = smem[lane] + smem[lane + off];
        QS_BARRIER_TG();
    }
    return smem[0];
}

QS_FUNC QS_FORCEINLINE float qs_tg_reduce_sum_f32(
    QS_SHARED_PTR(float) smem,
    qs_u32 lane,
    qs_u32 n,
    float val
) {
    const float out = qs_tg_reduce_sum_f32_last_use(smem, lane, n, val);
    QS_BARRIER_TG();
    return out;
}

QS_FUNC QS_FORCEINLINE float qs_tg_reduce_max_f32(
    QS_SHARED_PTR(float) smem,
    qs_u32 lane,
    qs_u32 n,
    float val
) {
    smem[lane] = val;
    QS_BARRIER_TG();
    for (qs_u32 off = n >> 1u; off > 0u; off >>= 1u) {
        if (lane < off) {
            const float o = smem[lane + off];
            if (o > smem[lane]) smem[lane] = o;
        }
        QS_BARRIER_TG();
    }
    const float out = smem[0];
    QS_BARRIER_TG();
    return out;
}

struct QsTgArgmaxF32 {
    float val;
    qs_u32 idx;
};

// Deterministic argmax reduction (smallest index wins on tie).
// `*_last_use` omits ONLY the trailing post-read barrier (same rule as `qs_tg_reduce_sum_f32_last_use`).
QS_FUNC QS_FORCEINLINE QsTgArgmaxF32 qs_tg_reduce_argmax_f32_last_use(
    QS_SHARED_PTR(float) s_val,
    QS_SHARED_PTR(qs_u32) s_idx,
    qs_u32 lane,
    qs_u32 n,
    float val,
    qs_u32 idx
) {
    s_val[lane] = val;
    s_idx[lane] = idx;
    QS_BARRIER_TG();
    for (qs_u32 off = n >> 1u; off > 0u; off >>= 1u) {
        if (lane < off) {
            const float ov = s_val[lane + off];
            const qs_u32 oi = s_idx[lane + off];
            const float cv = s_val[lane];
            const qs_u32 ci = s_idx[lane];
            if (ov > cv || (ov == cv && oi < ci)) {
                s_val[lane] = ov;
                s_idx[lane] = oi;
            }
        }
        QS_BARRIER_TG();
    }
    QsTgArgmaxF32 out;
    out.val = s_val[0];
    out.idx = s_idx[0];
    return out;
}

QS_FUNC QS_FORCEINLINE QsTgArgmaxF32 qs_tg_reduce_argmax_f32(
    QS_SHARED_PTR(float) s_val,
    QS_SHARED_PTR(qs_u32) s_idx,
    qs_u32 lane,
    qs_u32 n,
    float val,
    qs_u32 idx
) {
    const QsTgArgmaxF32 out = qs_tg_reduce_argmax_f32_last_use(s_val, s_idx, lane, n, val, idx);
    QS_BARRIER_TG();
    return out;
}

// Single-owner 32-lane Q8_1 F32 activation block quantizer + store.
// `*_last_use` keeps the barrier between the `amax` and `sum_q` reductions (since `s_buf32`
// is reused internally) and omits ONLY the trailing barrier after `sum_q`; safe ONLY when no
// thread writes `s_buf32` again after this call. Default callers must use `qs_tg_store_q8_1_f32_block`.
QS_FUNC QS_FORCEINLINE void qs_tg_store_q8_1_f32_block_last_use(
    QS_GLOBAL_PTR(qs_u8) out_q8,
    qs_u64 block_byte_off,
    qs_u32 lane,
    float val,
    QS_SHARED_PTR(float) s_buf32,
    bool active_write
) {
    const float xf = qs_q8_1_f32_sanitize_lane(val);
    const float amax = qs_tg_reduce_max_f32(s_buf32, lane, 32u, qs_fabs(xf));
    const QsQ8_1F32Scale sc = qs_q8_1_f32_compute_scale(amax);
    const qs_i8 qi = qs_round_rne_clamp_i8(xf * sc.inv);
    const float sum_q = qs_tg_reduce_sum_f32_last_use(s_buf32, lane, 32u, (float)((int)qi));
    if (active_write) {
        if (lane == 0u) {
            QS_GLOBAL_PTR(float) hdr = (QS_GLOBAL_PTR(float))&out_q8[block_byte_off];
            hdr[0] = sc.d;
            hdr[1] = qs_q8_1_f32_compute_sum(sc.d, sum_q);
        }
        out_q8[block_byte_off + 8u + (qs_u64)lane] = (qs_u8)qi;
    }
}

QS_FUNC QS_FORCEINLINE void qs_tg_store_q8_1_f32_block(
    QS_GLOBAL_PTR(qs_u8) out_q8,
    qs_u64 block_byte_off,
    qs_u32 lane,
    float val,
    QS_SHARED_PTR(float) s_buf32,
    bool active_write
) {
    qs_tg_store_q8_1_f32_block_last_use(out_q8, block_byte_off, lane, val, s_buf32, active_write);
    QS_BARRIER_TG();
}

// Single-owner 16x16 HINT4M group-32 lookup table (int8 weights indexed by (m4 << 4) | nibble).
#if defined(__METAL_VERSION__)
QS_UNUSED constant int8_t qs_hint4_lut_g32[256] = {
#else
QS_UNUSED static constexpr qs_i8 qs_hint4_lut_g32[256] = {
#endif
     -56,  -42,  -33,  -26,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   26,   33,   42,   56,
     -61,  -46,  -36,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   36,   46,   61,
     -65,  -49,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   49,   65,
     -70,  -53,  -42,  -32,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   32,   42,   53,   70,
     -74,  -57,  -44,  -34,  -26,  -18,  -11,   -4,    4,   11,   18,   26,   34,   44,   57,   74,
     -80,  -60,  -47,  -37,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   37,   47,   60,   80,
     -82,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   82,
     -89,  -67,  -53,  -41,  -31,  -21,  -13,   -4,    4,   13,   21,   31,   41,   53,   67,   89,
     -92,  -71,  -56,  -43,  -32,  -23,  -13,   -4,    4,   13,   23,   32,   43,   56,   71,   92,
     -98,  -75,  -58,  -45,  -34,  -24,  -14,   -5,    5,   14,   24,   34,   45,   58,   75,   98,
    -103,  -78,  -61,  -47,  -36,  -25,  -15,   -5,    5,   15,   25,   36,   47,   61,   78,  103,
    -108,  -82,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   82,  108,
    -111,  -88,  -67,  -52,  -39,  -27,  -16,   -5,    5,   16,   27,   39,   52,   67,   88,  111,
    -127,  -83,  -68,  -54,  -41,  -28,  -17,   -6,    6,   17,   28,   41,   54,   68,   83,  127,
    -116,  -92,  -72,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   72,   92,  116,
    -127,  -97,  -73,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   73,   97,  127
};

// Exact OCP MXFP4 E2M1 x 2 integer table (lossless int8 mapping; paired with 0.5 * e8m0 scale).
#if defined(__METAL_VERSION__)
QS_UNUSED constant int8_t qs_mxfp4_e2m1_x2_i8[16] = {
#else
QS_UNUSED static constexpr qs_i8 qs_mxfp4_e2m1_x2_i8[16] = {
#endif
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// 256-entry packed byte -> 2 x int8 (2 * E2M1) lookup table (512B in constant cache).
// Entry b = (hi << 4) | lo stores little-endian u16:
//   low byte  (bits 0..7)  = (uint8_t)qs_mxfp4_e2m1_x2_i8[lo]
//   high byte (bits 8..15) = (uint8_t)qs_mxfp4_e2m1_x2_i8[hi]
// Decodes both nibbles of a packed MXFP4 byte in one lookup with zero shift/mask ALU.
#if defined(__METAL_VERSION__)
QS_UNUSED constant ushort qs_mxfp4_byte_to_i8x2[256] = {
#else
QS_UNUSED static constexpr qs_u16 qs_mxfp4_byte_to_i8x2[256] = {
#endif
    0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
    0x0100u, 0x0101u, 0x0102u, 0x0103u, 0x0104u, 0x0106u, 0x0108u, 0x010Cu, 0x0100u, 0x01FFu, 0x01FEu, 0x01FDu, 0x01FCu, 0x01FAu, 0x01F8u, 0x01F4u,
    0x0200u, 0x0201u, 0x0202u, 0x0203u, 0x0204u, 0x0206u, 0x0208u, 0x020Cu, 0x0200u, 0x02FFu, 0x02FEu, 0x02FDu, 0x02FCu, 0x02FAu, 0x02F8u, 0x02F4u,
    0x0300u, 0x0301u, 0x0302u, 0x0303u, 0x0304u, 0x0306u, 0x0308u, 0x030Cu, 0x0300u, 0x03FFu, 0x03FEu, 0x03FDu, 0x03FCu, 0x03FAu, 0x03F8u, 0x03F4u,
    0x0400u, 0x0401u, 0x0402u, 0x0403u, 0x0404u, 0x0406u, 0x0408u, 0x040Cu, 0x0400u, 0x04FFu, 0x04FEu, 0x04FDu, 0x04FCu, 0x04FAu, 0x04F8u, 0x04F4u,
    0x0600u, 0x0601u, 0x0602u, 0x0603u, 0x0604u, 0x0606u, 0x0608u, 0x060Cu, 0x0600u, 0x06FFu, 0x06FEu, 0x06FDu, 0x06FCu, 0x06FAu, 0x06F8u, 0x06F4u,
    0x0800u, 0x0801u, 0x0802u, 0x0803u, 0x0804u, 0x0806u, 0x0808u, 0x080Cu, 0x0800u, 0x08FFu, 0x08FEu, 0x08FDu, 0x08FCu, 0x08FAu, 0x08F8u, 0x08F4u,
    0x0C00u, 0x0C01u, 0x0C02u, 0x0C03u, 0x0C04u, 0x0C06u, 0x0C08u, 0x0C0Cu, 0x0C00u, 0x0CFFu, 0x0CFEu, 0x0CFDu, 0x0CFCu, 0x0CFAu, 0x0CF8u, 0x0CF4u,
    0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
    0xFF00u, 0xFF01u, 0xFF02u, 0xFF03u, 0xFF04u, 0xFF06u, 0xFF08u, 0xFF0Cu, 0xFF00u, 0xFFFFu, 0xFFFEu, 0xFFFDu, 0xFFFCu, 0xFFFAu, 0xFFF8u, 0xFFF4u,
    0xFE00u, 0xFE01u, 0xFE02u, 0xFE03u, 0xFE04u, 0xFE06u, 0xFE08u, 0xFE0Cu, 0xFE00u, 0xFEFFu, 0xFEFEu, 0xFEFDu, 0xFEFCu, 0xFEFAu, 0xFEF8u, 0xFEF4u,
    0xFD00u, 0xFD01u, 0xFD02u, 0xFD03u, 0xFD04u, 0xFD06u, 0xFD08u, 0xFD0Cu, 0xFD00u, 0xFDFFu, 0xFDFEu, 0xFDFDu, 0xFDFCu, 0xFDFAu, 0xFDF8u, 0xFDF4u,
    0xFC00u, 0xFC01u, 0xFC02u, 0xFC03u, 0xFC04u, 0xFC06u, 0xFC08u, 0xFC0Cu, 0xFC00u, 0xFCFFu, 0xFCFEu, 0xFCFDu, 0xFCFCu, 0xFCFAu, 0xFCF8u, 0xFCF4u,
    0xFA00u, 0xFA01u, 0xFA02u, 0xFA03u, 0xFA04u, 0xFA06u, 0xFA08u, 0xFA0Cu, 0xFA00u, 0xFAFFu, 0xFAFEu, 0xFAFDu, 0xFAFCu, 0xFAFAu, 0xFAF8u, 0xFAF4u,
    0xF800u, 0xF801u, 0xF802u, 0xF803u, 0xF804u, 0xF806u, 0xF808u, 0xF80Cu, 0xF800u, 0xF8FFu, 0xF8FEu, 0xF8FDu, 0xF8FCu, 0xF8FAu, 0xF8F8u, 0xF8F4u,
    0xF400u, 0xF401u, 0xF402u, 0xF403u, 0xF404u, 0xF406u, 0xF408u, 0xF40Cu, 0xF400u, 0xF4FFu, 0xF4FEu, 0xF4FDu, 0xF4FCu, 0xF4FAu, 0xF4F8u, 0xF4F4u
};

#if defined(__METAL_VERSION__)
// Single-owner Metal 8-byte OCP MXFP4 (16 low-first E2M1 nibbles) -> 16 exact `2 * E2M1` int8
// values packed as `uint4`, using 8 lookups into the 512B constant-cache `qs_mxfp4_byte_to_i8x2`.
QS_FUNC QS_FORCEINLINE uint4 qs_fmt_mxfp4_u64_to_i8x16(ulong packed8) {
    const uint2 u = as_type<uint2>(packed8);
    const uchar4 v0 = as_type<uchar4>(u.x);
    const uchar4 v1 = as_type<uchar4>(u.y);
    const ushort p0 = qs_mxfp4_byte_to_i8x2[v0.x];
    const ushort p1 = qs_mxfp4_byte_to_i8x2[v0.y];
    const ushort p2 = qs_mxfp4_byte_to_i8x2[v0.z];
    const ushort p3 = qs_mxfp4_byte_to_i8x2[v0.w];
    const ushort p4 = qs_mxfp4_byte_to_i8x2[v1.x];
    const ushort p5 = qs_mxfp4_byte_to_i8x2[v1.y];
    const ushort p6 = qs_mxfp4_byte_to_i8x2[v1.z];
    const ushort p7 = qs_mxfp4_byte_to_i8x2[v1.w];
    return uint4(
        as_type<uint>(ushort2(p0, p1)),
        as_type<uint>(ushort2(p2, p3)),
        as_type<uint>(ushort2(p4, p5)),
        as_type<uint>(ushort2(p6, p7))
    );
}
#endif

// Locked #181/#111/#223 5-slot StorageRefs loader parameter block with per-slot expert/row strides.
struct QsLoaderParams {
    QS_GLOBAL_CONST_PTR(qs_u8) data;
    QS_GLOBAL_CONST_PTR(qs_u8) scales;
    QS_GLOBAL_CONST_PTR(qs_u8) biases_or_zeros;
    QS_GLOBAL_CONST_PTR(qs_u8) aux0;
    QS_GLOBAL_CONST_PTR(qs_u8) aux1;
    qs_u32 rows;
    qs_u32 cols;
    qs_u32 group_size;
    qs_u32 data_row_stride_bytes;
    qs_u32 scales_row_stride_bytes;
    qs_u32 flags;
    qs_u64 expert_stride_bytes[5];
};

// Compile-time type identity and fusion hook tree combinators (#223, strictly C++14).
template <typename A, typename B>
struct qs_is_same {
    QS_STATIC_CONSTEXPR bool value = false;
};
template <typename A>
struct qs_is_same<A, A> {
    QS_STATIC_CONSTEXPR bool value = true;
};

struct QsIdentityHook {
    QS_STATIC_CONSTEXPR bool is_identity = true;
};

template <typename Pro, typename Mid, typename Epi>
struct QsChain {
    typedef Pro prologue_t;
    typedef Mid node_t;
    typedef Epi epilogue_t;
};

// Zero-overhead empty hook primitives for #223 compile-time template slots.
struct QsIdentityPrologue {
    struct Params {};
    static QS_DEVICE QS_FORCEINLINE float apply(float x, qs_u32, qs_u32, QS_CONST_REF(Params)) {
        return x;
    }
};

struct QsIdentityEpilogue {
    struct Params {};
    static QS_DEVICE QS_FORCEINLINE float apply(float x, qs_u32, qs_u32, QS_CONST_REF(Params)) {
        return x;
    }
};

// Self-contained freestanding IEEE-754 exp/sigmoid/silu (zero external libcalls, zero ocml/libdevice).
// Required for freestanding `-nogpulib -nogpuinc` AMDGPU (gfx1151/gfx1201/gfx942) Form A kernels
// so bit-identical evaluation holds across Metal, CUDA, HIP, RDNA, CDNA, and CPU reference (#207).
QS_FUNC QS_FORCEINLINE float qs_exp_freestanding_f32(float x) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    if (qs_isnan_f32(x)) return x;
    if (x <= -88.72283935546875f) return 0.0f;
    if (x >= 88.72283935546875f) return qs_bits_to_f32(0x7F800000u);
    const float kf = qs_rint_rne(x * QS_LOG2E_F);
    const int k = (int)kf;
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.428606765330187045e-6f;
    const float r = (x - kf * ln2_hi) - kf * ln2_lo;
    float p = 1.98412698e-4f;       // 1/5040
    p = p * r + 1.38888889e-3f;     // 1/720
    p = p * r + 8.33333333e-3f;     // 1/120
    p = p * r + 4.16666667e-2f;     // 1/24
    p = p * r + 1.66666667e-1f;     // 1/6
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    if (k < -126) {
        const float s1 = qs_bits_to_f32((qs_u32)(k + 191) << 23u);
        const float s2 = qs_bits_to_f32((qs_u32)(63) << 23u); // 2^-64
        return (p * s1) * s2;
    }
    if (k > 127) {
        const float s1 = qs_bits_to_f32((qs_u32)(k + 63) << 23u);
        const float s2 = qs_bits_to_f32((qs_u32)(191) << 23u); // 2^64
        return (p * s1) * s2;
    }
    const float scale = qs_bits_to_f32((qs_u32)(k + 127) << 23u);
    return p * scale;
}

QS_FUNC QS_FORCEINLINE float qs_sigmoid_freestanding_f32(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + qs_exp_freestanding_f32(-x));
    }
    const float e = qs_exp_freestanding_f32(x);
    return e / (1.0f + e);
}

QS_FUNC QS_FORCEINLINE float qs_silu_freestanding_f32(float x) {
    return x * qs_sigmoid_freestanding_f32(x);
}

QS_FUNC QS_FORCEINLINE float qs_swiglu_freestanding_f32(float gate, float up) {
    return qs_silu_freestanding_f32(gate) * up;
}

struct qs__offsetof_self_check {
    qs_u32 first;
    qs_u32 second;
};
QS_STATIC_ASSERT(QS_OFFSETOF(qs__offsetof_self_check, first) == 0u, "QS_OFFSETOF first field mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(qs__offsetof_self_check, second) == 4u, "QS_OFFSETOF second field mismatch");

#endif // QS_KERNEL_H
