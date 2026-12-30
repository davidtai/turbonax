"""4-bit-to-int8 quantization formats built on HINT8 (H256 + B256F): tables, pack and unpack. Rounding that
writes a pack runs on the GPU (gpu_lut.round_tensor); the numpy rounders are tests/reference."""

from .common import (
    E2M1,
    H256_MAT,
    bf16_round,
    eval_metrics,
    make_test_suite,
    quant_affine4_g64,
    quant_mxfp4,
    quant_nvfp4,
    rotate_h256,
    splitmix64_signs,
)
from .block_lm16 import LM16_I8, LM16_RAW, pack_lm16_b256f, unpack_lm16_to_int8
from .block_lut import (
    HINT4_LUT_G16,
    HINT4_LUT_G32,
    b256_plane_block_bytes,
    baseline_lut,
    pack_codes_b256_plane,
    unpack_codes_b256_plane,
    unpack_lut_moe,
    unpack_lut_to_int8,
)
from .trellis import (
    build_trellis_table,
    decode_i8_mul1,
    decode_i8_nib8,
    pack_trellis_open256,
    pack_trellis_tb256,
    unpack_trellis_open256,
    unpack_trellis_tb256,
)

__all__ = [
    "E2M1",
    "H256_MAT",
    "HINT4_LUT_G16",
    "HINT4_LUT_G32",
    "LM16_I8",
    "LM16_RAW",
    "b256_plane_block_bytes",
    "baseline_lut",
    "bf16_round",
    "build_trellis_table",
    "decode_i8_mul1",
    "decode_i8_nib8",
    "eval_metrics",
    "make_test_suite",
    "pack_codes_b256_plane",
    "pack_lm16_b256f",
    "pack_trellis_open256",
    "pack_trellis_tb256",
    "quant_affine4_g64",
    "quant_mxfp4",
    "quant_nvfp4",
    "rotate_h256",
    "splitmix64_signs",
    "unpack_codes_b256_plane",
    "unpack_lm16_to_int8",
    "unpack_lut_moe",
    "unpack_lut_to_int8",
    "unpack_trellis_open256",
    "unpack_trellis_tb256",
]
