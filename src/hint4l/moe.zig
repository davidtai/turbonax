//! TurboNAX HINT4L (L4G16-H256-B256F & L4G32-H256-B256F) 3D MoE kernels:
//!   - `unpackHint4lMoeToI8`: decode packed U8 + U64/U32 micro-scales -> exact INT8 [E, N, K]
//!   - `moeGemvHint4lB256`: decode gather-GEMV (M=1..16, Stage-1 or Stage-2)
//!   - `moeGemvHint4lStage2WeightedSum`: decode Stage-2 across topk + weighted sum -> [M, K_OUT]
//!   - `coopGemmHint4lB256`: prefill BM=64 BN=128 cooperative NAX grouped GEMM
//!   - `coopGemmHint4lStage2ScatterB256`: prefill BM=64 BN=128 NAX Stage-2 + weighted atomic scatter-reduce

const std = @import("std");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const bf64 = @import("../w8a8/w8a8_block_f64.zig");
const host = @import("../host.zig");
const arrays = @import("../arrays.zig");
const hint8_gemv = @import("../w8a8/hint8_gemv.zig");
const hint8_moe = @import("../w8a8/hint8_moe.zig");
const hint8_moe_fused = @import("../w8a8/hint8_moe_fused.zig");

const SIGN_LUT_HEADER = @import("../w8a8/sign_lut.zig").SIGN_LUT_HEADER;

pub const MOE_SRC = @embedFile("moe.metal");
pub const LUT_HEADER = SIGN_LUT_HEADER ++ "\n" ++ @embedFile("lut.metal");
pub const MPP_HEADER = @embedFile("../mpp.metal");

pub const HINT4_LUT_G16 = [16][16]i8{
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ -42, -32, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ -48, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ -60, -45, -35, -28, -21, -14, -9, -3, 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ -66, -50, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ -72, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ -78, -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ -83, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ -90, -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ -94, -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127 },
};

pub const HINT4_LUT_G32 = [16][16]i8{
    .{ -56, -42, -33, -26, -19, -13, -8, -3, 3, 8, 13, 19, 26, 33, 42, 56 },
    .{ -61, -46, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 46, 61 },
    .{ -65, -49, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 49, 65 },
    .{ -70, -53, -42, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 42, 53, 70 },
    .{ -74, -57, -44, -34, -26, -18, -11, -4, 4, 11, 18, 26, 34, 44, 57, 74 },
    .{ -80, -60, -47, -37, -27, -19, -11, -4, 4, 11, 19, 27, 37, 47, 60, 80 },
    .{ -82, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 82 },
    .{ -89, -67, -53, -41, -31, -21, -13, -4, 4, 13, 21, 31, 41, 53, 67, 89 },
    .{ -92, -71, -56, -43, -32, -23, -13, -4, 4, 13, 23, 32, 43, 56, 71, 92 },
    .{ -98, -75, -58, -45, -34, -24, -14, -5, 5, 14, 24, 34, 45, 58, 75, 98 },
    .{ -103, -78, -61, -47, -36, -25, -15, -5, 5, 15, 25, 36, 47, 61, 78, 103 },
    .{ -108, -82, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 82, 108 },
    .{ -111, -88, -67, -52, -39, -27, -16, -5, 5, 16, 27, 39, 52, 67, 88, 111 },
    .{ -127, -83, -68, -54, -41, -28, -17, -6, 6, 17, 28, 41, 54, 68, 83, 127 },
    .{ -116, -92, -72, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 72, 92, 116 },
    .{ -127, -97, -73, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 73, 97, 127 },
};

pub const HINT4_LUT_G16_M8 = [256][16]i8{
    .{ -20, -15, -12, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 12, 15, 20 }, // m=0
    .{ -21, -16, -12, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 12, 16, 21 }, // m=1
    .{ -21, -16, -13, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 13, 16, 21 }, // m=2
    .{ -22, -16, -13, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 13, 16, 22 }, // m=3
    .{ -22, -17, -13, -10, -8, -5, -3, -1, 1, 3, 5, 8, 10, 13, 17, 22 }, // m=4
    .{ -22, -17, -13, -10, -8, -5, -3, -1, 1, 3, 5, 8, 10, 13, 17, 22 }, // m=5
    .{ -23, -17, -14, -10, -8, -5, -3, -1, 1, 3, 5, 8, 10, 14, 17, 23 }, // m=6
    .{ -23, -18, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 11, 14, 18, 23 }, // m=7
    .{ -24, -18, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 11, 14, 18, 24 }, // m=8
    .{ -24, -18, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 11, 14, 18, 24 }, // m=9
    .{ -25, -17, -14, -11, -8, -6, -3, -1, 1, 3, 6, 8, 10, 15, 19, 25 }, // m=10
    .{ -25, -19, -15, -11, -9, -6, -4, -1, 1, 4, 6, 9, 11, 15, 19, 25 }, // m=11
    .{ -25, -19, -15, -12, -9, -6, -4, -1, 1, 4, 6, 9, 12, 15, 19, 25 }, // m=12
    .{ -26, -20, -15, -12, -9, -7, -4, -1, 1, 4, 6, 9, 12, 15, 20, 26 }, // m=13
    .{ -26, -20, -15, -12, -9, -6, -4, -1, 1, 4, 6, 9, 12, 15, 20, 26 }, // m=14
    .{ -26, -20, -16, -13, -10, -6, -3, -1, 2, 4, 7, 8, 11, 17, 20, 28 }, // m=15
    .{ -27, -20, -16, -12, -9, -6, -4, -1, 1, 4, 6, 9, 12, 16, 20, 27 }, // m=16
    .{ -26, -21, -16, -14, -10, -6, -4, -2, 1, 3, 7, 10, 14, 16, 21, 27 }, // m=17
    .{ -29, -21, -15, -13, -10, -7, -3, -1, 1, 5, 7, 10, 13, 15, 21, 28 }, // m=18
    .{ -27, -21, -17, -13, -10, -7, -4, -1, 1, 4, 7, 10, 13, 17, 21, 29 }, // m=19
    .{ -29, -22, -17, -13, -10, -7, -4, -1, 1, 4, 7, 10, 13, 17, 22, 29 }, // m=20
    .{ -29, -22, -17, -13, -10, -7, -4, -1, 1, 4, 7, 10, 13, 17, 22, 29 }, // m=21
    .{ -30, -22, -17, -14, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 22, 30 }, // m=22
    .{ -30, -23, -18, -15, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 24, 30 }, // m=23
    .{ -30, -24, -19, -14, -10, -7, -4, -1, 1, 4, 7, 10, 14, 18, 23, 28 }, // m=24
    .{ -33, -23, -18, -14, -11, -7, -4, -1, 1, 4, 7, 11, 14, 18, 23, 31 }, // m=25
    .{ -31, -24, -18, -14, -11, -7, -4, -1, 1, 4, 8, 11, 14, 18, 25, 31 }, // m=26
    .{ -32, -24, -19, -15, -11, -8, -4, -1, 1, 4, 8, 11, 15, 19, 24, 32 }, // m=27
    .{ -32, -24, -19, -16, -11, -8, -5, -2, 2, 5, 8, 11, 15, 19, 24, 32 }, // m=28
    .{ -32, -26, -19, -15, -11, -8, -5, -2, 2, 5, 8, 11, 15, 19, 27, 32 }, // m=29
    .{ -33, -25, -19, -15, -11, -8, -5, -2, 1, 5, 8, 11, 15, 18, 25, 34 }, // m=30
    .{ -33, -25, -20, -15, -11, -8, -5, -2, 2, 5, 8, 11, 15, 20, 25, 33 }, // m=31
    .{ -34, -26, -20, -15, -12, -8, -5, -2, 2, 5, 8, 12, 15, 20, 26, 34 }, // m=32
    .{ -34, -26, -20, -16, -12, -8, -5, -2, 2, 5, 8, 12, 16, 20, 26, 34 }, // m=33
    .{ -35, -26, -19, -16, -12, -8, -5, -2, 2, 5, 8, 12, 15, 19, 26, 37 }, // m=34
    .{ -35, -26, -21, -16, -12, -8, -5, -2, 2, 5, 8, 12, 16, 22, 26, 35 }, // m=35
    .{ -35, -30, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 35 }, // m=36
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 39 }, // m=37
    .{ -36, -27, -21, -17, -12, -9, -5, -2, 2, 5, 9, 12, 17, 21, 27, 36 }, // m=38
    .{ -37, -28, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 28, 37 }, // m=39
    .{ -37, -28, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 28, 37 }, // m=40
    .{ -37, -28, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 28, 37 }, // m=41
    .{ -38, -29, -22, -17, -13, -9, -5, -2, 2, 5, 9, 13, 17, 22, 29, 38 }, // m=42
    .{ -38, -29, -24, -18, -13, -9, -5, -2, 2, 5, 9, 13, 18, 23, 29, 36 }, // m=43
    .{ -41, -28, -23, -18, -13, -9, -6, -2, 2, 6, 9, 13, 18, 23, 29, 39 }, // m=44
    .{ -36, -30, -23, -18, -14, -9, -6, -2, 2, 6, 9, 14, 18, 23, 30, 39 }, // m=45
    .{ -40, -30, -23, -18, -14, -10, -6, -2, 2, 6, 10, 14, 18, 23, 30, 40 }, // m=46
    .{ -40, -30, -25, -18, -14, -10, -6, -2, 2, 6, 10, 14, 18, 25, 30, 40 }, // m=47
    .{ -39, -32, -24, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 24, 32, 39 }, // m=48
    .{ -41, -31, -24, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 24, 31, 45 }, // m=49
    .{ -44, -31, -24, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 24, 31, 39 }, // m=50
    .{ -42, -32, -27, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 }, // m=51
    .{ -42, -32, -25, -19, -15, -10, -6, -2, 2, 6, 10, 15, 19, 25, 32, 42 }, // m=52
    .{ -41, -32, -25, -20, -15, -10, -6, -2, 2, 6, 10, 15, 20, 25, 32, 41 }, // m=53
    .{ -44, -31, -25, -20, -15, -10, -6, -2, 2, 6, 10, 15, 20, 25, 32, 44 }, // m=54
    .{ -41, -34, -26, -20, -15, -10, -6, -2, 2, 6, 10, 15, 20, 26, 34, 43 }, // m=55
    .{ -44, -33, -26, -20, -15, -11, -6, -2, 2, 6, 11, 15, 20, 26, 33, 44 }, // m=56
    .{ -44, -33, -26, -20, -15, -11, -6, -2, 2, 6, 11, 15, 20, 26, 33, 44 }, // m=57
    .{ -45, -34, -26, -20, -15, -11, -6, -2, 2, 6, 11, 15, 20, 26, 34, 49 }, // m=58
    .{ -45, -34, -27, -21, -16, -11, -6, -2, 2, 6, 11, 16, 21, 27, 34, 45 }, // m=59
    .{ -45, -34, -27, -21, -16, -11, -6, -2, 2, 6, 11, 16, 21, 27, 34, 45 }, // m=60
    .{ -46, -35, -27, -21, -16, -11, -7, -2, 2, 7, 11, 16, 21, 27, 38, 46 }, // m=61
    .{ -46, -38, -27, -21, -16, -11, -7, -2, 2, 7, 11, 16, 21, 27, 35, 46 }, // m=62
    .{ -47, -34, -28, -21, -16, -11, -7, -2, 2, 7, 11, 16, 21, 28, 34, 47 }, // m=63
    .{ -46, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 23, 28, 36, 43 }, // m=64
    .{ -54, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 49 }, // m=65
    .{ -48, -36, -28, -22, -17, -12, -7, -2, 2, 7, 12, 17, 22, 28, 34, 48 }, // m=66
    .{ -47, -38, -30, -22, -17, -12, -7, -2, 2, 7, 12, 17, 22, 30, 38, 46 }, // m=67
    .{ -48, -37, -29, -21, -17, -12, -7, -2, 2, 7, 12, 17, 21, 29, 37, 53 }, // m=68
    .{ -45, -37, -29, -24, -17, -12, -7, -2, 2, 7, 12, 17, 24, 29, 37, 49 }, // m=69
    .{ -50, -38, -28, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 28, 38, 50 }, // m=70
    .{ -50, -38, -32, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 32, 38, 47 }, // m=71
    .{ -50, -38, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 38, 50 }, // m=72
    .{ -51, -40, -30, -23, -18, -12, -7, -2, 2, 7, 12, 18, 22, 30, 42, 51 }, // m=73
    .{ -49, -41, -30, -25, -18, -12, -7, -2, 2, 7, 12, 18, 25, 30, 39, 49 }, // m=74
    .{ -52, -38, -33, -24, -18, -12, -7, -2, 2, 7, 12, 18, 24, 31, 38, 52 }, // m=75
    .{ -52, -37, -31, -24, -18, -13, -7, -2, 2, 7, 13, 18, 24, 31, 37, 52 }, // m=76
    .{ -53, -40, -31, -24, -18, -13, -7, -2, 2, 7, 13, 18, 24, 31, 44, 53 }, // m=77
    .{ -53, -40, -31, -24, -18, -13, -8, -2, 2, 8, 13, 18, 24, 31, 40, 53 }, // m=78
    .{ -55, -40, -33, -25, -18, -13, -8, -3, 3, 8, 13, 18, 25, 33, 40, 49 }, // m=79
    .{ -52, -44, -32, -25, -19, -13, -8, -3, 3, 8, 13, 20, 25, 32, 41, 52 }, // m=80
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 }, // m=81
    .{ -56, -39, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 39, 56 }, // m=82
    .{ -50, -42, -35, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 35, 42, 53 }, // m=83
    .{ -55, -42, -33, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 33, 42, 55 }, // m=84
    .{ -61, -41, -33, -26, -19, -13, -8, -3, 3, 8, 13, 19, 26, 33, 41, 59 }, // m=85
    .{ -54, -45, -33, -26, -19, -14, -8, -3, 3, 8, 14, 19, 26, 33, 45, 54 }, // m=86
    .{ -57, -42, -36, -26, -20, -14, -8, -3, 3, 8, 14, 20, 26, 34, 41, 57 }, // m=87
    .{ -57, -43, -34, -26, -20, -14, -8, -3, 3, 8, 14, 20, 26, 34, 43, 57 }, // m=88
    .{ -58, -44, -33, -25, -20, -14, -8, -3, 3, 8, 14, 20, 25, 33, 44, 64 }, // m=89
    .{ -58, -44, -33, -28, -20, -14, -8, -3, 3, 8, 14, 20, 28, 33, 44, 58 }, // m=90
    .{ -55, -44, -36, -27, -20, -14, -8, -3, 3, 8, 14, 20, 27, 37, 44, 56 }, // m=91
    .{ -59, -47, -35, -27, -19, -14, -8, -3, 3, 8, 14, 19, 27, 35, 50, 59 }, // m=92
    .{ -59, -45, -35, -27, -20, -14, -8, -3, 3, 8, 14, 20, 27, 35, 45, 59 }, // m=93
    .{ -67, -45, -35, -27, -21, -14, -8, -3, 3, 8, 14, 21, 27, 35, 42, 61 }, // m=94
    .{ -60, -44, -37, -29, -21, -14, -9, -3, 3, 9, 14, 21, 29, 37, 44, 60 }, // m=95
    .{ -57, -48, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 48, 57 }, // m=96
    .{ -63, -43, -34, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 35, 46, 67 }, // m=97
    .{ -61, -51, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 44, 61 }, // m=98
    .{ -62, -47, -39, -27, -21, -15, -9, -3, 3, 9, 15, 21, 27, 37, 47, 62 }, // m=99
    .{ -61, -47, -37, -31, -21, -15, -9, -3, 3, 9, 15, 21, 31, 37, 47, 57 }, // m=100
    .{ -64, -45, -37, -29, -22, -15, -9, -3, 3, 9, 15, 23, 29, 37, 45, 64 }, // m=101
    .{ -62, -50, -36, -29, -22, -15, -9, -3, 3, 9, 15, 22, 29, 36, 50, 62 }, // m=102
    .{ -58, -48, -40, -29, -22, -15, -9, -3, 3, 9, 15, 22, 29, 40, 48, 59 }, // m=103
    .{ -71, -47, -38, -28, -22, -15, -9, -3, 3, 9, 15, 22, 28, 38, 47, 69 }, // m=104
    .{ -62, -54, -38, -31, -22, -15, -9, -3, 3, 9, 15, 22, 31, 38, 51, 62 }, // m=105
    .{ -67, -49, -37, -30, -22, -16, -9, -3, 3, 9, 16, 22, 30, 37, 49, 67 }, // m=106
    .{ -65, -48, -40, -30, -22, -16, -9, -3, 3, 9, 16, 22, 30, 41, 48, 63 }, // m=107
    .{ -66, -50, -39, -30, -25, -16, -9, -3, 3, 9, 16, 25, 30, 39, 50, 66 }, // m=108
    .{ -66, -50, -39, -28, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 }, // m=109
    .{ -66, -50, -39, -33, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 }, // m=110
    .{ -71, -51, -40, -31, -23, -16, -8, -3, 3, 8, 16, 23, 33, 40, 51, 61 }, // m=111
    .{ -60, -51, -40, -31, -23, -16, -11, -3, 3, 11, 16, 23, 31, 40, 51, 64 }, // m=112
    .{ -72, -49, -39, -31, -23, -16, -10, -3, 3, 10, 16, 23, 31, 39, 49, 75 }, // m=113
    .{ -68, -51, -40, -31, -23, -16, -10, -3, 3, 10, 16, 23, 31, 40, 51, 68 }, // m=114
    .{ -63, -52, -42, -31, -24, -16, -10, -3, 3, 10, 16, 24, 31, 42, 55, 65 }, // m=115
    .{ -69, -50, -41, -34, -24, -18, -10, -3, 3, 10, 17, 24, 33, 41, 50, 69 }, // m=116
    .{ -69, -52, -41, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 41, 52, 69 }, // m=117
    .{ -70, -57, -39, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 39, 55, 70 }, // m=118
    .{ -65, -53, -44, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 44, 53, 63 }, // m=119
    .{ -76, -51, -42, -31, -24, -17, -10, -3, 3, 10, 17, 24, 31, 42, 51, 74 }, // m=120
    .{ -65, -55, -42, -34, -23, -17, -10, -3, 3, 10, 17, 23, 34, 42, 57, 68 }, // m=121
    .{ -69, -54, -42, -35, -27, -17, -10, -3, 3, 10, 17, 27, 33, 42, 54, 68 }, // m=122
    .{ -72, -52, -45, -33, -26, -17, -10, -3, 3, 10, 17, 25, 33, 45, 52, 72 }, // m=123
    .{ -68, -57, -45, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 45, 57, 68 }, // m=124
    .{ -79, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 32, 43, 55, 83 }, // m=125
    .{ -73, -53, -43, -36, -25, -18, -10, -3, 3, 10, 18, 25, 34, 43, 53, 78 }, // m=126
    .{ -72, -58, -43, -36, -25, -18, -10, -3, 3, 10, 18, 25, 34, 43, 60, 72 }, // m=127
    .{ -69, -55, -43, -31, -24, -16, -9, -5, 0, 9, 16, 28, 36, 42, 56, 79 }, // m=128
    .{ -83, -54, -47, -34, -25, -19, -12, -5, 4, 10, 20, 27, 34, 44, 57, 74 }, // m=129
    .{ -79, -54, -42, -32, -25, -17, -11, -1, 4, 10, 19, 25, 37, 46, 54, 70 }, // m=130
    .{ -75, -62, -47, -35, -24, -17, -9, -1, 6, 12, 18, 26, 33, 44, 56, 70 }, // m=131
    .{ -71, -60, -48, -37, -24, -17, -10, -4, 5, 11, 18, 24, 36, 47, 58, 73 }, // m=132
    .{ -76, -60, -42, -33, -27, -18, -8, -2, 5, 11, 16, 28, 35, 42, 53, 76 }, // m=133
    .{ -72, -60, -44, -32, -25, -19, -10, -4, 1, 8, 19, 25, 36, 44, 56, 74 }, // m=134
    .{ -78, -56, -46, -36, -25, -16, -11, -3, 4, 12, 18, 27, 35, 46, 63, 74 }, // m=135
    .{ -77, -58, -47, -38, -30, -20, -11, -5, 3, 14, 21, 26, 32, 47, 55, 76 }, // m=136
    .{ -78, -56, -49, -35, -28, -21, -9, -2, 4, 14, 20, 30, 39, 47, 57, 76 }, // m=137
    .{ -78, -61, -44, -34, -28, -20, -14, -6, 3, 14, 22, 28, 37, 46, 55, 77 }, // m=138
    .{ -72, -60, -48, -38, -27, -21, -8, -1, 4, 11, 21, 27, 36, 45, 59, 80 }, // m=139
    .{ -84, -65, -45, -37, -26, -20, -11, -5, 3, 12, 18, 28, 38, 46, 57, 79 }, // m=140
    .{ -74, -57, -46, -37, -30, -19, -12, -3, 6, 12, 21, 28, 36, 49, 62, 82 }, // m=141
    .{ -74, -63, -48, -34, -28, -21, -10, -2, 6, 13, 19, 25, 39, 46, 62, 82 }, // m=142
    .{ -76, -65, -44, -36, -28, -17, -9, -4, 2, 11, 18, 26, 35, 45, 65, 79 }, // m=143
    .{ -84, -63, -49, -38, -29, -16, -8, -1, 6, 11, 17, 26, 34, 51, 59, 80 }, // m=144
    .{ -83, -58, -50, -37, -25, -18, -9, -1, 6, 14, 20, 29, 39, 47, 64, 85 }, // m=145
    .{ -82, -63, -46, -36, -30, -23, -14, -4, 2, 12, 20, 31, 39, 46, 64, 83 }, // m=146
    .{ -82, -61, -49, -37, -30, -19, -9, -1, 4, 11, 21, 28, 40, 48, 60, 74 }, // m=147
    .{ -79, -67, -50, -35, -26, -18, -12, -6, 6, 13, 22, 28, 36, 50, 60, 83 }, // m=148
    .{ -90, -64, -52, -35, -27, -20, -13, -3, 3, 12, 18, 27, 38, 46, 64, 77 }, // m=149
    .{ -88, -60, -47, -36, -26, -18, -11, -4, 7, 15, 21, 31, 40, 52, 66, 81 }, // m=150
    .{ -79, -60, -50, -41, -31, -23, -13, -7, 2, 10, 20, 27, 41, 48, 67, 82 }, // m=151
    .{ -83, -68, -51, -38, -32, -22, -15, -6, 1, 9, 20, 28, 39, 54, 67, 81 }, // m=152
    .{ -80, -61, -50, -39, -31, -19, -14, -6, 6, 13, 19, 26, 37, 52, 64, 89 }, // m=153
    .{ -78, -62, -53, -42, -28, -21, -11, -5, 2, 9, 19, 30, 36, 52, 63, 84 }, // m=154
    .{ -84, -60, -50, -37, -30, -23, -10, -2, 6, 15, 20, 27, 40, 52, 62, 86 }, // m=155
    .{ -90, -64, -49, -42, -30, -20, -13, -3, 7, 14, 22, 32, 39, 50, 60, 88 }, // m=156
    .{ -90, -61, -51, -38, -32, -23, -13, -7, 4, 13, 22, 28, 38, 51, 66, 91 }, // m=157
    .{ -79, -67, -53, -42, -27, -20, -10, -3, 4, 10, 21, 29, 41, 48, 61, 90 }, // m=158
    .{ -86, -64, -51, -41, -31, -22, -11, -4, 3, 10, 21, 28, 38, 50, 72, 87 }, // m=159
    .{ -86, -70, -53, -38, -28, -20, -11, -5, 2, 9, 19, 32, 43, 49, 66, 81 }, // m=160
    .{ -84, -70, -51, -43, -28, -18, -11, -5, 5, 12, 23, 32, 40, 53, 68, 84 }, // m=161
    .{ -95, -67, -54, -37, -28, -21, -14, -3, 4, 10, 22, 30, 37, 54, 67, 90 }, // m=162
    .{ -86, -66, -53, -42, -30, -24, -15, -4, 7, 15, 23, 29, 39, 49, 72, 89 }, // m=163
    .{ -96, -64, -50, -38, -31, -23, -12, -6, 1, 13, 21, 30, 38, 55, 66, 97 }, // m=164
    .{ -88, -64, -51, -40, -33, -19, -12, -5, 3, 12, 19, 29, 44, 55, 69, 91 }, // m=165
    .{ -95, -66, -55, -41, -33, -23, -14, -5, 4, 10, 21, 33, 41, 53, 63, 85 }, // m=166
    .{ -84, -68, -57, -39, -29, -23, -16, -3, 3, 15, 22, 30, 43, 50, 63, 94 }, // m=167
    .{ -81, -66, -57, -44, -32, -21, -10, -2, 5, 14, 21, 28, 42, 51, 70, 97 }, // m=168
    .{ -97, -72, -56, -44, -31, -21, -10, -3, 7, 15, 23, 30, 42, 58, 71, 85 }, // m=169
    .{ -88, -67, -56, -45, -34, -22, -15, -7, 1, 12, 21, 31, 42, 56, 67, 90 }, // m=170
    .{ -90, -74, -49, -39, -31, -20, -13, -1, 5, 11, 19, 31, 44, 52, 70, 87 }, // m=171
    .{ -93, -75, -51, -42, -30, -24, -15, -6, 4, 16, 23, 32, 45, 53, 65, 93 }, // m=172
    .{ -86, -72, -57, -43, -30, -23, -11, -4, 5, 14, 22, 32, 46, 54, 73, 95 }, // m=173
    .{ -95, -66, -56, -45, -34, -25, -14, -7, 4, 16, 25, 34, 41, 52, 72, 96 }, // m=174
    .{ -90, -75, -52, -43, -32, -22, -13, -1, 6, 12, 24, 31, 42, 56, 76, 89 }, // m=175
    .{ -94, -73, -53, -43, -30, -21, -13, -2, 6, 15, 26, 34, 45, 57, 67, 103 }, // m=176
    .{ -93, -69, -52, -41, -34, -24, -14, -6, 1, 15, 25, 31, 42, 60, 73, 95 }, // m=177
    .{ -89, -73, -53, -41, -32, -25, -14, -5, 2, 10, 21, 36, 44, 58, 72, 99 }, // m=178
    .{ -104, -76, -55, -42, -33, -22, -12, -3, 6, 16, 22, 32, 42, 55, 66, 96 }, // m=179
    .{ -100, -69, -55, -45, -33, -22, -15, -6, 1, 14, 23, 33, 41, 53, 74, 105 }, // m=180
    .{ -93, -78, -56, -41, -31, -23, -14, -6, 2, 15, 23, 33, 47, 59, 78, 91 }, // m=181
    .{ -92, -73, -58, -45, -36, -20, -13, -6, 8, 14, 20, 33, 41, 57, 77, 91 }, // m=182
    .{ -93, -70, -58, -47, -36, -25, -16, -2, 5, 12, 25, 33, 47, 59, 78, 96 }, // m=183
    .{ -110, -74, -59, -43, -34, -23, -12, -4, 2, 14, 23, 35, 46, 61, 72, 88 }, // m=184
    .{ -101, -73, -59, -46, -36, -21, -11, -5, 4, 13, 20, 36, 48, 58, 68, 94 }, // m=185
    .{ -102, -68, -56, -46, -35, -23, -16, -3, 8, 16, 26, 35, 47, 55, 77, 92 }, // m=186
    .{ -93, -70, -61, -44, -34, -24, -12, -4, 7, 15, 22, 35, 44, 57, 68, 97 }, // m=187
    .{ -100, -78, -58, -46, -36, -24, -14, -2, 5, 13, 23, 33, 49, 58, 70, 100 }, // m=188
    .{ -97, -72, -61, -43, -32, -25, -15, -7, 4, 17, 24, 34, 49, 61, 71, 88 }, // m=189
    .{ -102, -72, -61, -47, -34, -24, -17, -7, 7, 13, 22, 36, 46, 62, 72, 100 }, // m=190
    .{ -96, -72, -58, -46, -33, -25, -13, -5, 4, 12, 24, 34, 46, 60, 80, 111 }, // m=191
    .{ -97, -82, -64, -44, -34, -22, -14, -5, 3, 11, 22, 36, 47, 58, 74, 102 }, // m=192
    .{ -102, -78, -63, -45, -32, -25, -15, -5, 3, 14, 27, 36, 44, 58, 71, 109 }, // m=193
    .{ -95, -78, -57, -48, -37, -26, -15, -8, 6, 13, 27, 37, 46, 61, 80, 95 }, // m=194
    .{ -101, -80, -64, -48, -31, -22, -15, -5, 7, 17, 22, 33, 48, 61, 79, 104 }, // m=195
    .{ -103, -74, -64, -48, -37, -27, -12, -5, 2, 14, 22, 32, 46, 61, 73, 103 }, // m=196
    .{ -103, -84, -59, -50, -36, -27, -13, -5, 8, 18, 24, 32, 43, 59, 77, 100 }, // m=197
    .{ -96, -78, -60, -50, -39, -25, -17, -7, 2, 13, 27, 38, 47, 59, 78, 104 }, // m=198
    .{ -107, -79, -58, -49, -36, -23, -14, -6, 6, 17, 24, 39, 51, 62, 75, 94 }, // m=199
    .{ -119, -78, -59, -47, -37, -23, -13, -7, 2, 16, 23, 39, 46, 57, 77, 103 }, // m=200
    .{ -105, -84, -58, -46, -35, -22, -12, -2, 6, 16, 27, 37, 50, 63, 77, 104 }, // m=201
    .{ -112, -72, -58, -47, -34, -26, -16, -5, 3, 12, 24, 38, 46, 63, 81, 101 }, // m=202
    .{ -103, -78, -58, -46, -39, -26, -16, -8, 3, 12, 25, 34, 46, 61, 87, 105 }, // m=203
    .{ -112, -76, -66, -51, -37, -22, -13, -4, 4, 16, 23, 35, 48, 60, 77, 114 }, // m=204
    .{ -100, -82, -66, -52, -40, -25, -17, -4, 6, 14, 23, 35, 51, 66, 82, 98 }, // m=205
    .{ -101, -76, -64, -53, -38, -24, -15, -8, 8, 15, 25, 34, 50, 63, 76, 109 }, // m=206
    .{ -103, -87, -67, -51, -34, -24, -13, -3, 8, 16, 27, 38, 48, 61, 84, 112 }, // m=207
    .{ -100, -85, -60, -47, -34, -25, -17, -4, 4, 14, 26, 39, 47, 67, 78, 107 }, // m=208
    .{ -111, -86, -65, -46, -37, -25, -17, -7, 8, 17, 26, 35, 53, 64, 74, 111 }, // m=209
    .{ -112, -82, -67, -51, -36, -27, -16, -8, 3, 13, 27, 35, 46, 60, 86, 99 }, // m=210
    .{ -107, -82, -64, -52, -38, -24, -12, -2, 6, 13, 23, 38, 50, 64, 82, 105 }, // m=211
    .{ -110, -93, -60, -46, -36, -26, -13, -3, 4, 12, 28, 39, 50, 69, 87, 113 }, // m=212
    .{ -115, -88, -65, -50, -40, -27, -16, -3, 7, 14, 24, 35, 48, 67, 80, 109 }, // m=213
    .{ -107, -83, -63, -46, -35, -27, -17, -8, 7, 15, 23, 36, 48, 60, 78, 119 }, // m=214
    .{ -114, -75, -64, -50, -38, -26, -14, -5, 6, 16, 28, 40, 53, 66, 78, 112 }, // m=215
    .{ -105, -83, -66, -54, -38, -26, -14, -5, 3, 14, 27, 39, 54, 69, 85, 106 }, // m=216
    .{ -107, -75, -64, -49, -40, -28, -18, -7, 7, 15, 28, 38, 49, 69, 81, 102 }, // m=217
    .{ -119, -90, -62, -48, -37, -24, -15, -8, 2, 14, 25, 36, 52, 69, 80, 121 }, // m=218
    .{ -107, -93, -66, -52, -38, -29, -16, -5, 5, 19, 30, 38, 53, 63, 76, 108 }, // m=219
    .{ -101, -84, -66, -50, -39, -27, -15, -7, 8, 17, 28, 43, 55, 70, 88, 105 }, // m=220
    .{ -109, -80, -70, -53, -36, -25, -18, -8, 5, 19, 27, 37, 52, 67, 88, 115 }, // m=221
    .{ -108, -83, -67, -55, -41, -30, -18, -7, 7, 15, 29, 38, 54, 63, 89, 111 }, // m=222
    .{ -116, -89, -68, -48, -37, -29, -18, -8, 2, 15, 29, 42, 54, 64, 82, 109 }, // m=223
    .{ -120, -75, -63, -53, -41, -24, -15, -2, 5, 15, 24, 41, 52, 66, 86, 114 }, // m=224
    .{ -107, -87, -71, -52, -37, -25, -15, -7, 4, 17, 30, 41, 55, 64, 86, 123 }, // m=225
    .{ -117, -83, -71, -57, -42, -25, -14, -7, 4, 13, 29, 39, 50, 71, 90, 105 }, // m=226
    .{ -116, -80, -69, -52, -37, -30, -16, -2, 8, 17, 30, 40, 53, 71, 89, 116 }, // m=227
    .{ -115, -81, -68, -57, -37, -26, -17, -6, 6, 18, 29, 43, 50, 74, 88, 114 }, // m=228
    .{ -127, -88, -71, -49, -40, -25, -15, -6, 4, 19, 29, 39, 55, 68, 84, 119 }, // m=229
    .{ -127, -86, -67, -54, -42, -29, -20, -5, 5, 14, 25, 37, 56, 69, 80, 117 }, // m=230
    .{ -114, -84, -70, -51, -40, -30, -17, -7, 4, 15, 26, 38, 54, 73, 95, 111 }, // m=231
    .{ -111, -94, -73, -50, -38, -30, -19, -9, 9, 18, 26, 42, 53, 69, 89, 116 }, // m=232
    .{ -117, -96, -68, -55, -38, -27, -14, -6, 7, 16, 31, 43, 58, 71, 91, 112 }, // m=233
    .{ -122, -89, -73, -58, -41, -25, -18, -8, 8, 16, 28, 37, 49, 68, 91, 120 }, // m=234
    .{ -121, -85, -75, -51, -41, -25, -15, -7, 8, 17, 32, 42, 53, 73, 87, 118 }, // m=235
    .{ -111, -91, -67, -58, -42, -32, -15, -6, 4, 14, 31, 39, 58, 70, 83, 113 }, // m=236
    .{ -119, -97, -74, -48, -38, -28, -15, -6, 7, 18, 28, 38, 55, 66, 85, 127 }, // m=237
    .{ -118, -87, -74, -54, -39, -30, -14, -6, 5, 14, 30, 39, 59, 68, 80, 119 }, // m=238
    .{ -119, -87, -74, -59, -43, -31, -15, -3, 5, 16, 28, 40, 52, 65, 92, 123 }, // m=239
    .{ -120, -89, -74, -55, -41, -28, -20, -9, 7, 16, 26, 43, 57, 76, 90, 127 }, // m=240
    .{ -112, -90, -67, -56, -44, -32, -20, -3, 5, 14, 26, 38, 55, 73, 89, 127 }, // m=241
    .{ -118, -89, -74, -56, -41, -31, -18, -9, 4, 19, 28, 45, 58, 67, 106, 127 }, // m=242
    .{ -112, -96, -67, -57, -43, -29, -19, -9, 8, 17, 31, 40, 52, 75, 93, 127 }, // m=243
    .{ -127, -89, -66, -52, -38, -27, -15, -3, 9, 20, 29, 42, 52, 63, 97, 119 }, // m=244
    .{ -127, -79, -65, -51, -40, -30, -16, -6, 3, 16, 31, 42, 59, 76, 90, 127 }, // m=245
    .{ -127, -96, -70, -59, -44, -31, -17, -4, 9, 20, 33, 46, 61, 74, 86, 116 }, // m=246
    .{ -127, -88, -74, -61, -43, -27, -15, -8, 5, 18, 30, 46, 56, 73, 86, 120 }, // m=247
    .{ -127, -89, -77, -56, -44, -33, -20, -8, 5, 15, 32, 43, 60, 69, 105, 124 }, // m=248
    .{ -117, -102, -65, -55, -40, -30, -18, -4, 5, 21, 33, 44, 59, 74, 95, 127 }, // m=249
    .{ -123, -102, -71, -53, -42, -31, -16, -4, 7, 17, 30, 44, 55, 82, 100, 122 }, // m=250
    .{ -127, -91, -71, -60, -43, -30, -16, -6, 7, 15, 27, 41, 52, 78, 94, 118 }, // m=251
    .{ -127, -94, -80, -55, -42, -27, -19, -3, 7, 20, 32, 41, 54, 79, 95, 127 }, // m=252
    .{ -127, -92, -79, -56, -47, -29, -19, -6, 5, 16, 26, 44, 62, 74, 94, 118 }, // m=253
    .{ -127, -100, -79, -54, -38, -27, -17, -7, 8, 16, 28, 42, 58, 70, 101, 127 }, // m=254
    .{ -119, -94, -77, -61, -47, -31, -17, -7, 9, 19, 30, 43, 59, 69, 101, 127 }, // m=255
};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
const GemvH4CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, batch_topk: bool, rows_sg: c_int, gs: c_int, n_lut: u32, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4CfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, rows_sg: c_int, gs: c_int, n_lut: u32, with_shared: bool, inline_act_rot: u8, act_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage1SwigluH4CfgKey = struct { total_pairs: c_int, inter: c_int, k: c_int, topk: c_int, gs: c_int, n_lut: u32, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const UnpackH4CfgKey = struct { e: c_int, n: c_int, k: c_int, gs: c_int, n_lut: u32 };
const GroupedH4CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, apply_score: bool, gs: c_int, n_lut: u32, max_u: c_int, x_dt: mlx.mlx_dtype, sc_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const GemvH4I8CfgKey = struct { total_pairs: c_int, n: c_int, k: c_int, topk: c_int, is_stage1: bool, gs: c_int, n_lut: u32, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4I8CfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32, with_shared: bool, out_dt: mlx.mlx_dtype };
const CoopGemmH4CfgKey = struct { total_pairs: c_int, max_tiles: c_int, n: c_int, k: c_int, is_mapped: bool, gs: c_int, n_lut: u32, out_dt: mlx.mlx_dtype };
const Stage1SwqH4CfgKey = struct { total_pairs: c_int, max_tiles: c_int, inter: c_int, k: c_int, is_mapped: bool, gs: c_int, n_lut: u32 };
const Stage2ScH4CfgKey = struct { m_rows: c_int, max_tiles: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32 };
const RoutePairH4CfgKey = struct { max_tiles: c_int };
const Stage1PairMH4CfgKey = struct { total_pairs: c_int, max_ptiles: c_int, inter: c_int, k: c_int, is_mapped: bool, gs: c_int, n_lut: u32 };
const Stage2PairMH4CfgKey = struct { m_rows: c_int, max_ptiles: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32 };
const Stage2H4DetI32FinCfgKey = struct { m_rows: c_int, k_out: c_int, out_dt: mlx.mlx_dtype, vec_w: c_int, tg_x: c_int, tg_y: c_int };
const GemvH4SharedCfgKey = struct { m_rows: c_int, n: c_int, k: c_int, topk: c_int, gs: c_int, n_lut: u32, x_dt: mlx.mlx_dtype, ind_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
const Stage2H4InlineSharedCfgKey = struct { m_rows: c_int, k_out: c_int, inter: c_int, topk: c_int, gs: c_int, n_lut: u32, act_dt: mlx.mlx_dtype, out_dt: mlx.mlx_dtype };
var g_gemv_h4_cfgs: std.AutoHashMapUnmanaged(GemvH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_cfgs: std.AutoHashMapUnmanaged(Stage2H4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_unpack_h4_cfgs: std.AutoHashMapUnmanaged(UnpackH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_grouped_h4_cfgs: std.AutoHashMapUnmanaged(GroupedH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_h4_i8_cfgs: std.AutoHashMapUnmanaged(GemvH4I8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_i8_cfgs: std.AutoHashMapUnmanaged(Stage2H4I8CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_coop_h4_cfgs: std.AutoHashMapUnmanaged(CoopGemmH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_swiglu_h4_cfgs: std.AutoHashMapUnmanaged(Stage1SwigluH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_swq_h4_cfgs: std.AutoHashMapUnmanaged(Stage1SwqH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_sc_h4_cfgs: std.AutoHashMapUnmanaged(Stage2ScH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_sc_h4_det_cfgs: std.AutoHashMapUnmanaged(Stage2ScH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_route_pair_h4_cfgs: std.AutoHashMapUnmanaged(RoutePairH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s1_pairm_h4_cfgs: std.AutoHashMapUnmanaged(Stage1PairMH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_pairm_h4_cfgs: std.AutoHashMapUnmanaged(Stage2PairMH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_pairm_h4_det_cfgs: std.AutoHashMapUnmanaged(Stage2PairMH4CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_s2_h4_fin_cfgs: std.AutoHashMapUnmanaged(Stage2H4DetI32FinCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_gemv_h4_shared_cfgs: std.AutoHashMapUnmanaged(GemvH4SharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_stage2_h4_inline_shared_cfgs: std.AutoHashMapUnmanaged(Stage2H4InlineSharedCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var unpack_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var gemv_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage1_swiglu_gemv_kernel: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_inline_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_rot_gemv_kernel: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_rot_gemv_shared_kernel: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_swrot_gemv_kernel: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_swrot_gemv_shared_kernel: [4]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage1_gemv_i8_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_i8_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var stage2_gemv_i8_shared_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);
var coop_gemm_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_scatter_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage2_scatter_det_i32_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var stage1_swiglu_quant_kernel: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var route_pair_tiles_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage1_swiglu_quant_pairm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_scatter_pairm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_scatter_pairm_det_i32_kernel: ?mlx.mlx_fast_metal_kernel = null;
var stage2_det_i32_fin_kernel: ?mlx.mlx_fast_metal_kernel = null;
var grouped_gemv_kernel: [5]?mlx.mlx_fast_metal_kernel = @splat(null);

fn hint4lDetI32Enabled() bool {
    if (std.c.getenv("TNX_HINT4L_MOE_S2_DET_I32")) |raw| {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        return std.mem.eql(u8, sp, "2");
    }
    return false;
}

fn lutIdx(n_lut: u32) usize {
    return if (n_lut == 256) 1 else 0;
}

fn m8LutModeForM(m_rows: c_int) usize {
    if (std.c.getenv("TNX_HINT4_M8_LUT_MODE")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "0")) return 0;
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "3")) return 3;
    }
    return if (m_rows <= 1) 3 else 1;
}

fn decodeSlotIdxForM(n_lut: u32, m_rows: c_int) usize {
    return if (n_lut == 256) (1 + m8LutModeForM(m_rows)) else 0;
}

fn m8Stage1RowsSg(total_pairs: c_int, n: c_int) c_int {
    _ = total_pairs;
    if (@rem(n, 16) != 0) return 1;
    if (std.c.getenv("TNX_HINT4_M8_ROWS_SG")) |v| {
        const s = std.mem.span(v);
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
    }
    return 1;
}

fn buildKernel(
    kname: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    hdr: [*:0]const u8,
    atomic_out: bool,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kern = mlx.mlx_fast_metal_kernel_new(kname, in_vec, out_vec, MOE_SRC, hdr, true, atomic_out);
    if (kern.ctx == null) return error.MetalKernelCompileFailed;
    return kern;
}

fn getUnpackKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (unpack_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_unpack_i8_m8" else "hint4l_moe_unpack_i8",
        &.{ "W", "MS" },
        &.{"Q"},
        if (li == 1) "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 256\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    unpack_kernel[li] = k;
    return k;
}

fn m8Header(comptime prefix: [:0]const u8, mode: usize) [:0]const u8 {
    return switch (mode) {
        0 => prefix ++ "#define HINT4_M8_LUT_MODE 0\n" ++ LUT_HEADER,
        1 => prefix ++ "#define HINT4_M8_LUT_MODE 1\n" ++ LUT_HEADER,
        2 => prefix ++ "#define HINT4_M8_LUT_MODE 2\n" ++ LUT_HEADER,
        else => prefix ++ "#define HINT4_M8_LUT_MODE 3\n" ++ LUT_HEADER,
    };
}

fn m8Name(comptime base: []const u8, mode: usize) [*:0]const u8 {
    return switch (mode) {
        0 => base ++ "_l0",
        1 => base ++ "_l1",
        2 => base ++ "_l2",
        else => base ++ "_l3",
    };
}

fn getGemvKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (gemv_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_m8", slot - 1) else "hint4l_moe_gemv",
        &.{ "X_ROT", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 256\n", slot - 1) else "#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    gemv_kernel[slot] = k;
    return k;
}

fn getGemvSharedKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (gemv_shared_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_shared_m8", slot - 1) else "hint4l_moe_gemv_shared",
        &.{ "X_ROT", "W", "MS", "WS", "INDS", "W_SGU", "WS_SGU" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 256\n#define WITH_SHARED_S1 1\n", slot - 1) else "#define HINT4_MOE_MODE 2\n#define HINT4_N_LUT 16\n#define WITH_SHARED_S1 1\n" ++ LUT_HEADER,
        false,
    );
    gemv_shared_kernel[slot] = k;
    return k;
}

fn getStage2InlineSharedKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_inline_shared_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_inline_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_inline_shared",
        &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "W_SDN", "WS_SDN", "GATE" },
        &.{"OUT"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 2\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 2\n" ++ LUT_HEADER,
        false,
    );
    stage2_inline_shared_kernel[slot] = k;
    return k;
}

fn getStage1SwigluGemvKernel(m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const mode = m8LutModeForM(m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_swiglu_gemv_kernel[mode]) |k| return k;
    const k = try buildKernel(
        m8Name("hint4l_moe_gemv_stage1_swiglu_m8", mode),
        &.{ "X_ROT", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        m8Header("#define HINT4_MOE_MODE 10\n#define HINT4_N_LUT 256\n", mode),
        false,
    );
    stage1_swiglu_gemv_kernel[mode] = k;
    return k;
}

fn getStage2GemvKernel(with_shared: bool, inline_act_rot: u8, n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    if (inline_act_rot != 0) {
        std.debug.assert(n_lut == 256);
        const mode = m8LutModeForM(m_rows);
        _ = std.c.pthread_mutex_lock(&g_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_mu);
        if (inline_act_rot == 2) {
            if (with_shared) {
                if (stage2_swrot_gemv_shared_kernel[mode]) |k| return k;
                const k = try buildKernel(
                    m8Name("hint4l_moe_gemv_stage2_swrot_wsum_shared_m8", mode),
                    &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
                    &.{"OUT"},
                    m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 2\n", mode),
                    false,
                );
                stage2_swrot_gemv_shared_kernel[mode] = k;
                return k;
            }
            if (stage2_swrot_gemv_kernel[mode]) |k| return k;
            const k = try buildKernel(
                m8Name("hint4l_moe_gemv_stage2_swrot_wsum_m8", mode),
                &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
                &.{"OUT"},
                m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 2\n", mode),
                false,
            );
            stage2_swrot_gemv_kernel[mode] = k;
            return k;
        }
        if (with_shared) {
            if (stage2_rot_gemv_shared_kernel[mode]) |k| return k;
            const k = try buildKernel(
                m8Name("hint4l_moe_gemv_stage2_rot_wsum_shared_m8", mode),
                &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
                &.{"OUT"},
                m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n#define INLINE_ACT_ROT 1\n", mode),
                false,
            );
            stage2_rot_gemv_shared_kernel[mode] = k;
            return k;
        }
        if (stage2_rot_gemv_kernel[mode]) |k| return k;
        const k = try buildKernel(
            m8Name("hint4l_moe_gemv_stage2_rot_wsum_m8", mode),
            &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
            &.{"OUT"},
            m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n#define INLINE_ACT_ROT 1\n", mode),
            false,
        );
        stage2_rot_gemv_kernel[mode] = k;
        return k;
    }
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (with_shared) {
        if (stage2_gemv_shared_kernel[slot]) |k| return k;
        const k = try buildKernel(
            if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_shared_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_shared",
            &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n" ++ LUT_HEADER,
            false,
        );
        stage2_gemv_shared_kernel[slot] = k;
        return k;
    }
    if (stage2_gemv_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum",
        &.{ "ACT_ROT", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n", slot - 1) else "#define HINT4_MOE_MODE 3\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n" ++ LUT_HEADER,
        false,
    );
    stage2_gemv_kernel[slot] = k;
    return k;
}

fn getStage1GemvI8Kernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_gemv_i8_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_i8_m8", slot - 1) else "hint4l_moe_gemv_i8",
        &.{ "XQ", "XS", "W", "MS", "WS", "INDS" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 8\n#define HINT4_N_LUT 256\n", slot - 1) else "#define HINT4_MOE_MODE 8\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    stage1_gemv_i8_kernel[slot] = k;
    return k;
}

fn getStage2GemvI8Kernel(with_shared: bool, n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (with_shared) {
        if (stage2_gemv_i8_shared_kernel[slot]) |k| return k;
        const k = try buildKernel(
            if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_shared_i8_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_shared_i8",
            &.{ "ACT_Q", "ACT_S", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES", "SHARED", "GATE" },
            &.{"OUT"},
            if (slot != 0) m8Header("#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 256\n#define WITH_SHARED 1\n", slot - 1) else "#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 16\n#define WITH_SHARED 1\n" ++ LUT_HEADER,
            false,
        );
        stage2_gemv_i8_shared_kernel[slot] = k;
        return k;
    }
    if (stage2_gemv_i8_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_gemv_stage2_wsum_i8_m8", slot - 1) else "hint4l_moe_gemv_stage2_wsum_i8",
        &.{ "ACT_Q", "ACT_S", "W_DN", "MS_DN", "WS_DN", "INDS", "SCORES" },
        &.{"OUT"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 256\n#define WITH_SHARED 0\n", slot - 1) else "#define HINT4_MOE_MODE 9\n#define HINT4_N_LUT 16\n#define WITH_SHARED 0\n" ++ LUT_HEADER,
        false,
    );
    stage2_gemv_i8_kernel[slot] = k;
    return k;
}

fn getCoopGemmKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (coop_gemm_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_b256_gemm_m8" else "hint4l_moe_coop_b256_gemm",
        &.{ "XQ", "W", "MS", "XS", "WS", "TILES", "TCOUNT", "RMAP" },
        &.{"Y"},
        if (li == 1) "#define HINT4_MOE_MODE 4\n#define HINT4_N_LUT 256\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 4\n#define HINT4_N_LUT 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    coop_gemm_kernel[li] = k;
    return k;
}

fn getStage2ScatterKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage2_scatter_b256_m8" else "hint4l_moe_coop_stage2_scatter_b256",
        &.{ "XQ", "W", "MS", "XS", "WS", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        if (li == 1) "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 256\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 16\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_kernel[li] = k;
    return k;
}

fn getStage2ScatterDetI32Kernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_det_i32_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage2_scatter_det_i32_b256_m8" else "hint4l_moe_coop_stage2_scatter_det_i32_b256",
        &.{ "XQ", "W", "MS", "XS", "WS", "TILES", "TCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "Y_HI", "Y_OVF" },
        if (li == 1) "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 256\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 5\n#define HINT4_N_LUT 16\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_det_i32_kernel[li] = k;
    return k;
}

fn getStage1SwigluQuantKernel(n_lut: u32) !mlx.mlx_fast_metal_kernel {
    const li = lutIdx(n_lut);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_swiglu_quant_kernel[li]) |k| return k;
    const k = try buildKernel(
        if (li == 1) "hint4l_moe_coop_stage1_swiglu_quant_b256_m8" else "hint4l_moe_coop_stage1_swiglu_quant_b256",
        &.{ "XQ", "W_GU", "MS_GU", "XS", "WS_GU", "TILES", "TCOUNT", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        if (li == 1) "#define HINT4_MOE_MODE 6\n#define HINT4_N_LUT 256\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER else "#define HINT4_MOE_MODE 6\n#define HINT4_N_LUT 16\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    stage1_swiglu_quant_kernel[li] = k;
    return k;
}

fn getRoutePairTilesKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (route_pair_tiles_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_route_pair_tiles",
        &.{ "TILES", "TCOUNT" },
        &.{ "PTILES", "PCOUNT" },
        "#define HINT4_MOE_MODE 13\n",
        false,
    );
    route_pair_tiles_kernel = k;
    return k;
}

fn getStage1SwigluQuantPairMKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage1_swiglu_quant_pairm_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_coop_stage1_swiglu_quant_pairm_m8",
        &.{ "XQ", "W_GU", "MS_GU", "XS", "WS_GU", "PTILES", "PCOUNT", "RMAP" },
        &.{ "ACT_Q", "ACT_S" },
        "#define HINT4_MOE_MODE 11\n#define HINT4_N_LUT 256\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        false,
    );
    stage1_swiglu_quant_pairm_kernel = k;
    return k;
}

fn getStage2ScatterPairMKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_pairm_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_coop_stage2_scatter_pairm_m8",
        &.{ "XQ", "W", "MS", "XS", "WS", "PTILES", "PCOUNT", "ORDER", "SCORES" },
        &.{"Y"},
        "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 256\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_pairm_kernel = k;
    return k;
}

fn getStage2ScatterPairMDetI32Kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_scatter_pairm_det_i32_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_coop_stage2_scatter_pairm_det_i32_m8",
        &.{ "XQ", "W", "MS", "XS", "WS", "PTILES", "PCOUNT", "ORDER", "SCORES" },
        &.{ "Y", "Y_HI", "Y_OVF" },
        "#define HINT4_MOE_MODE 12\n#define HINT4_N_LUT 256\n#define HINT4_DET_I32_MODE 2\n#include <metal_atomic>\n" ++ MPP_HEADER ++ "\n" ++ LUT_HEADER,
        true,
    );
    stage2_scatter_pairm_det_i32_kernel = k;
    return k;
}

fn getStage2DetI32FinKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (stage2_det_i32_fin_kernel) |k| return k;
    const k = try buildKernel(
        "hint4l_moe_det_i32_fin_dual",
        &.{ "Y_ACC", "Y_HI", "Y_OVF" },
        &.{"Y"},
        "#define HINT4_MOE_MODE 14\n",
        false,
    );
    stage2_det_i32_fin_kernel = k;
    return k;
}

fn finalizeHint4lDetI32(
    y_acc: mlx.mlx_array,
    y_hi: mlx.mlx_array,
    y_ovf: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const vec_w: c_int = if (@rem(k_out, 8) == 0 and @divExact(k_out, 8) >= 32) 8 else if (@rem(k_out, 4) == 0) 4 else 1;
    const c_tot = @divExact(k_out, vec_w);
    const tg_x: c_int = @min(@as(c_int, 256), c_tot);
    const tg_y: c_int = if (tg_x <= 32) 4 else if (tg_x == 64) 2 else 1;
    const kern = try getStage2DetI32FinKernel();
    const key = Stage2H4DetI32FinCfgKey{ .m_rows = m_rows, .k_out = k_out, .out_dt = out_dt, .vec_w = vec_w, .tg_x = tg_x, .tg_y = tg_y };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_h4_fin_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const grid_x = @divTrunc(c_tot + tg_x - 1, tg_x) * tg_x;
        const grid_y = @divTrunc(m_rows + tg_y - 1, tg_y) * tg_y;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_x, tg_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OUT_T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_ROWS", m_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "VEC_W", vec_w));
        try g_s2_h4_fin_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ y_acc, y_hi, y_ovf };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, kcfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn getGroupedGemvKernel(n_lut: u32, m_rows: c_int) !mlx.mlx_fast_metal_kernel {
    const slot = decodeSlotIdxForM(n_lut, m_rows);
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (grouped_gemv_kernel[slot]) |k| return k;
    const k = try buildKernel(
        if (slot != 0) m8Name("hint4l_moe_grouped_gemv_b256_m8", slot - 1) else "hint4l_moe_grouped_gemv_b256",
        &.{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" },
        &.{"Y"},
        if (slot != 0) m8Header("#define HINT4_MOE_MODE 7\n#define HINT4_N_LUT 256\n", slot - 1) else "#define HINT4_MOE_MODE 7\n#define HINT4_N_LUT 16\n" ++ LUT_HEADER,
        false,
    );
    grouped_gemv_kernel[slot] = k;
    return k;
}

const GroupMsInfo = struct { gs: c_int, n_lut: u32 };

fn validateGroupAndMs(ms: mlx.mlx_array, group_size: u32, k: c_int) !GroupMsInfo {
    if (group_size != 16 and group_size != 32) return error.TurboNaxBadShape;
    const dt = mlx.mlx_array_dtype(ms);
    if (group_size == 16 and dt == .uint8) {
        const sh = mlx.getShape(ms);
        if (sh.len < 1 or sh[sh.len - 1] != @divExact(k, 16)) return error.TurboNaxBadShape;
        return .{ .gs = 16, .n_lut = 256 };
    }
    const expected_dt: mlx.mlx_dtype = if (group_size == 16) .uint64 else .uint32;
    if (dt != expected_dt) return error.TurboNaxBadShape;
    return .{ .gs = @intCast(group_size), .n_lut = 16 };
}

/// Bit-exact GPU decode of 3D HINT4L MoE weights (`[E, N, K/2] uint8` + `mscales`) to `[E, N, K] int8`.
pub fn unpackHint4lMoeToI8(
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    e: c_int,
    n: c_int,
    k: c_int,
    group_size: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (e < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const kern = try getUnpackKernel(gm.n_lut);
    const key = UnpackH4CfgKey{ .e = e, .n = n, .k = k, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_unpack_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ e, n, k };
        const total_rows = e * n;
        const total_chunks32: usize = @as(usize, @intCast(total_rows)) * @as(usize, @intCast(@divExact(k, 32)));
        // 256 threads * 4 chunks64/thread * 2 chunks32/chunk64 = 2048 chunks32 per TG
        const chunks_per_tg: usize = 256 * 8;
        const num_tgs: usize = (total_chunks32 + chunks_per_tg - 1) / chunks_per_tg;
        const grid_x: c_int = @intCast(num_tgs * 256);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 3, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid_x, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_ROWS", total_rows));
        try g_unpack_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ w, ms };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    try mlx.check(mlx.mlx_vector_array_get(&q, out_vec, 0));
    return q;
}

/// Gather-GEMV over pre-rotated activations (`X_ROT`) for HINT4L 3D experts (`M = 1..16`).
pub fn moeGemvHint4lB256(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const batch_topk = false;
    const est_m: c_int = @max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk));
    const rows_sg: c_int = if (!batch_topk and gm.n_lut == 256 and is_stage1) m8Stage1RowsSg(total_pairs, n) else 1;
    const grid_y = if (batch_topk) @divExact(total_pairs, topk) else total_pairs;
    const kern = try getGemvKernel(gm.n_lut, est_m);
    const key = GemvH4CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .batch_topk = batch_topk, .rows_sg = rows_sg, .gs = gs, .n_lut = gm.n_lut, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_gemv_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = if (rows_sg == 2) @divExact(n, 16) else @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BATCH_TOPK", @intFromBool(batch_topk)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_gemv_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Fused Stage-1 gather-GEMV over HINT4L routed experts + dense HINT8 `shared_gate_up [N, K]` -> `[M*topk + M, N]`.
pub fn moeGemvHint4lB256WithShared(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    w_sgu: mlx.mlx_array, // [N, K] int8
    ws_sgu: mlx.mlx_array, // [K/256, N] f32
    m_rows: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    const total_pairs = m_rows * topk;
    if (m_rows < 1 or topk < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sgu) != .int8 or mlx.mlx_array_dtype(ws_sgu) != .float32) return error.TurboNaxBadShape;
    const wsg_sh = mlx.getShape(w_sgu);
    const wss_sh = mlx.getShape(ws_sgu);
    if (wsg_sh.len != 2 or wsg_sh[0] != n or wsg_sh[1] != k) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(k, 256) or wss_sh[1] != n) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const total_rows = total_pairs + m_rows;
    const kern = try getGemvSharedKernel(gm.n_lut, m_rows);
    const key = GemvH4SharedCfgKey{ .m_rows = m_rows, .n = n, .k = k, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_gemv_h4_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_rows, n };
        const n_blocks = @divTrunc(n + 7, 8);
        const sh_blocks = @divTrunc(m_rows + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs + sh_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "BATCH_TOPK", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOTAL_PAIRS", total_pairs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_gemv_h4_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds, w_sgu, ws_sgu };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}
pub fn moeGemvHint4lStage1Swiglu(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    inter: c_int,
    k: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or inter < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    if (gm.n_lut != 256) return error.TurboNaxBadShape;
    const gs = gm.gs;

    const kern = try getStage1SwigluGemvKernel(@max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk)));
    const key = Stage1SwigluH4CfgKey{ .total_pairs = total_pairs, .inter = inter, .k = k, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .x_dt = x_dt, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_swiglu_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, inter };
        const n_blocks = @divTrunc(inter + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s1_swiglu_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Expert-grouped small-M HINT4L GEMV (`M = 4..16`, Stage-1 or Stage-2 with optional score scaling).
pub fn moeGroupedGemvHint4lB256(
    x_rot: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    grp: *const hint8_moe_fused.GroupSmallMOut,
    scores_opt: ?mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    const x_dt = mlx.mlx_array_dtype(x_rot);
    if (x_dt != .float32 and x_dt != .bfloat16 and x_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    var dummy_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy_sc);
    const scores_arr = if (scores_opt) |sc| blk_s: {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, sc, &[_]c_int{total_pairs}, 1, s));
        dummy_sc = flat;
        break :blk_s flat;
    } else blk_d: {
        var one: f32 = 1.0;
        dummy_sc = mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .float32);
        break :blk_d dummy_sc;
    };
    const sc_dt = mlx.mlx_array_dtype(scores_arr);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;

    const kern = try getGroupedGemvKernel(gm.n_lut, @max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk)));
    const key = GroupedH4CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .apply_score = scores_opt != null, .gs = gs, .n_lut = gm.n_lut, .max_u = grp.max_u, .x_dt = x_dt, .sc_dt = sc_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_grouped_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, grp.max_u, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", x_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "ST", sc_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "APPLY_SCORE", @intFromBool(scores_opt != null)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_grouped_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ x_rot, w, ms, ws, grp.active_exp, grp.exp_off, grp.num_active, grp.sorted_pair, scores_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

fn launchHint4lStage2Wsum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    inline_act_rot: u8,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_rot);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    if (inline_act_rot != 0 and (gm.n_lut != 256 or inter != 512 or topk > 8)) return error.TurboNaxBadShape;
    const gs = gm.gs;

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, s));
    }

    const rows_sg: c_int = 1;
    const kern = try getStage2GemvKernel(with_shared, inline_act_rot, gm.n_lut, m_rows);
    const key = Stage2H4CfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .rows_sg = rows_sg, .gs = gs, .n_lut = gm.n_lut, .with_shared = with_shared, .inline_act_rot = inline_act_rot, .act_dt = act_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_stage2_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = if (rows_sg == 2) @divExact(k_out, 16) else @divTrunc(k_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", rows_sg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_stage2_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ms_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    } else {
        const ins = [_]mlx.mlx_array{ act_rot, w_dn, ms_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

/// Decode multi-row (`M = 1..16`) Stage-2 gather-GEMV across `topk` experts + weighted sum -> `[m_rows, k_out]`.
pub fn moeGemvHint4lStage2WeightedSum(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_rot, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, 0, s);
}

/// Decode multi-row (`M = 1..16`) HINT4L Stage-2 gather-GEMV + inline HINT8 `shared_down [k_out, inter]` + `sigmoid(gate)` add.
pub fn moeGemvHint4lStage2WeightedSumInlineShared(
    act_rot_all: mlx.mlx_array, // [M*topk + M, inter]
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    w_sdn: mlx.mlx_array, // [k_out, inter] int8
    ws_sdn: mlx.mlx_array, // [inter/256, k_out] f32
    gate_logit: mlx.mlx_array, // [M, 1] or [M]
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    const act_dt = mlx.mlx_array_dtype(act_rot_all);
    if (act_dt != .float32 and act_dt != .bfloat16 and act_dt != .float16) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_sdn) != .int8 or mlx.mlx_array_dtype(ws_sdn) != .float32) return error.TurboNaxBadShape;
    const wsd_sh = mlx.getShape(w_sdn);
    const wss_sh = mlx.getShape(ws_sdn);
    if (wsd_sh.len != 2 or wsd_sh[0] != k_out or wsd_sh[1] != inter) return error.TurboNaxBadShape;
    if (wss_sh.len != 2 or wss_sh[0] != @divExact(inter, 256) or wss_sh[1] != k_out) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    const gt_dt = mlx.mlx_array_dtype(gate_logit);
    if (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;

    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    try mlx.check(mlx.mlx_reshape(&gate_1d, gate_logit, &[_]c_int{m_rows}, 1, s));

    const kern = try getStage2InlineSharedKernel(gm.n_lut, m_rows);
    const key = Stage2H4InlineSharedCfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .act_dt = act_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_stage2_h4_inline_shared_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 7, 8);
        const sh_blocks = @divTrunc(m_rows + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, sh_blocks, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "AT", act_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_SG", 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "M_TOK", m_rows));
        try g_stage2_h4_inline_shared_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_rot_all, w_dn, ms_dn, ws_dn, inds, scores, w_sdn, ws_sdn, gate_1d };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

/// Decode multi-row (`M = 1..16`) HINT4L Stage-2 gather-GEMV across `topk` experts + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2WeightedSumShared(
    act_rot: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_rot, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 0, s);
}

/// Decode multi-row (`M = 1..16`) HINT4L-M8 Stage-2 gather-GEMV with inline `splitmix64 + FWHT256` over unrotated `[total_pairs, 512]` activations.
pub fn moeGemvHint4lStage2RotWsum(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, 1, s);
}

/// Decode multi-row (`M = 1..16`) HINT4L-M8 Stage-2 gather-GEMV with inline rotation + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2RotWsumShared(
    act: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 1, s);
}

/// Decode multi-row (`M = 1..16`) HINT4L-M8 Stage-2 gather-GEMV with inline `SwiGLU + splitmix64 + FWHT256` over `[total_pairs, 1024]` Gate+Up output.
pub fn moeGemvHint4lStage2SwigluRotWsum(
    act_gate_up: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_gate_up, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, 2, s);
}

/// Decode multi-row (`M = 1..16`) HINT4L-M8 Stage-2 gather-GEMV with inline `SwiGLU + splitmix64 + FWHT256` + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2SwigluRotWsumShared(
    act_gate_up: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2Wsum(act_gate_up, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, 2, s);
}

/// W8A8 HINT4L decode gather-GEMV (`int8 x int8 -> int32` per 256-block, `M = 1..16`):
/// `xq [M, K]` int8, `xs [M, K/256]` f32, `w [E, N, K/2]` uint8, `ms` u64/u32, `ws [E, N, K/256]` f32, `inds [total_pairs]`.
pub fn moeGemvHint4lB256I8(
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    inds: mlx.mlx_array,
    total_pairs: c_int,
    n: c_int,
    k: c_int,
    topk: c_int,
    is_stage1: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or n < 1 or k < 256 or @rem(k, 256) != 0 or topk < 1) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(xs) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const kern = try getStage1GemvI8Kernel(gm.n_lut, @max(@as(c_int, 1), @divTrunc(total_pairs + topk - 1, topk)));
    const key = GemvH4I8CfgKey{ .total_pairs = total_pairs, .n = n, .k = k, .topk = topk, .is_stage1 = is_stage1, .gs = gs, .n_lut = gm.n_lut, .ind_dt = ind_dt, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_gemv_h4_i8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = @divTrunc(n + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, total_pairs, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "IND_T", ind_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_TOP", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IS_STAGE1", @intFromBool(is_stage1)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_gemv_h4_i8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ xq, xs, w, ms, ws, inds };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

fn launchHint4lStage2WsumI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_opt: ?mlx.mlx_array,
    gate_opt: ?mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(act_s) != .float32) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(w_dn) != .uint8 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ind_dt = mlx.mlx_array_dtype(inds);
    if (ind_dt != .uint32 and ind_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;

    const with_shared = shared_opt != null and gate_opt != null;
    var gate_1d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_1d);
    if (with_shared) {
        const sh_dt = mlx.mlx_array_dtype(shared_opt.?);
        const gt_dt = mlx.mlx_array_dtype(gate_opt.?);
        if ((sh_dt != .float32 and sh_dt != .bfloat16 and sh_dt != .float16) or
            (gt_dt != .float32 and gt_dt != .bfloat16 and gt_dt != .float16))
        {
            return error.TurboNaxBadShape;
        }
        try mlx.check(mlx.mlx_reshape(&gate_1d, gate_opt.?, &[_]c_int{m_rows}, 1, s));
    }

    const kern = try getStage2GemvI8Kernel(with_shared, gm.n_lut, m_rows);
    const key = Stage2H4I8CfgKey{ .m_rows = m_rows, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut, .with_shared = with_shared, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_stage2_h4_i8_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 7, 8);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, m_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K_OUT", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_stage2_h4_i8_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    if (with_shared) {
        const ins = [_]mlx.mlx_array{ act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores, shared_opt.?, gate_1d };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    } else {
        const ins = [_]mlx.mlx_array{ act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

/// W8A8 HINT4L decode Stage-2 across `topk` experts + weighted sum (`int8 x int8 -> int32` per 256-block).
pub fn moeGemvHint4lStage2WeightedSumI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2WsumI8(act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores, null, null, m_rows, k_out, inter, topk, group_size, out_dt, s);
}

/// W8A8 HINT4L decode Stage-2 across `topk` experts + weighted sum + fused shared-expert sigmoid-gated add.
pub fn moeGemvHint4lStage2WeightedSumSharedI8(
    act_q: mlx.mlx_array,
    act_s: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    shared_down: mlx.mlx_array,
    gate_logit: mlx.mlx_array,
    m_rows: c_int,
    k_out: c_int,
    inter: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    return launchHint4lStage2WsumI8(act_q, act_s, w_dn, ms_dn, ws_dn, inds, scores, shared_down, gate_logit, m_rows, k_out, inter, topk, group_size, out_dt, s);
}

/// Cooperative BM=64 BN=128 NAX grouped GEMM over HINT4L 3D experts (`WS [E, N, K/256]`).
pub fn coopGemmHint4lB256(
    xq: mlx.mlx_array,
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    n: c_int,
    k: c_int,
    is_mapped: bool,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or n < 1 or k < 256 or @rem(k, 256) != 0) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws) != .float32) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms, group_size, k);
    const gs = gm.gs;

    const kern = try getCoopGemmKernel(gm.n_lut);
    const key = CoopGemmH4CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .n = n, .k = k, .is_mapped = is_mapped, .gs = gs, .n_lut = gm.n_lut, .out_dt = out_dt };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_coop_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ total_pairs, n };
        const n_blocks = @divTrunc(n + 127, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", n));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_coop_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w, ms, xs, ws, tiles, tcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, out_vec, 0));
    return y;
}

/// Fused Stage-1 cooperative NAX GEMM (`BM=64, block_inter=256`) over HINT4L 3D experts + SwiGLU +
/// `splitmix64` sign + `H=256` FWHT + symmetric INT8 quantization (`F`), emitting
/// `(act_q [total_pairs, inter] int8, act_s [inter / 256, total_pairs] f32)`.
pub fn coopGemmHint4lStage1SwigluQuantB256(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    inter: c_int,
    k: c_int,
    is_mapped: bool,
    group_size: u32,
    s: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    if (total_pairs < 1 or max_tiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_gu, group_size, k);
    const gs = gm.gs;

    const kern = try getStage1SwigluQuantKernel(gm.n_lut);
    const key = Stage1SwqH4CfgKey{ .total_pairs = total_pairs, .max_tiles = max_tiles, .inter = inter, .k = k, .is_mapped = is_mapped, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_swq_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        const nb_inter = @divExact(inter, 256);
        const ssh = [_]c_int{ nb_inter, total_pairs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 256, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s1_swq_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_gu, ms_gu, xs, ws_gu, tiles, tcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Fused Stage-2 cooperative NAX grouped GEMM over HINT4L 3D experts + weighted atomic scatter-reduce -> `[m_rows, k_out]`.
pub fn coopGemmHint4lStage2ScatterB256(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_tiles: c_int,
    k_out: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_tiles < 1 or m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;

    if (hint4lDetI32Enabled()) {
        const kern = try getStage2ScatterDetI32Kernel(gm.n_lut);
        const key = Stage2ScH4CfgKey{ .m_rows = m_rows, .max_tiles = max_tiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_s2_sc_h4_det_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ m_rows, k_out };
            const ovf_sh = [_]c_int{1};
            const n_blocks = @divTrunc(k_out + 127, 128);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, max_tiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
            try g_s2_sc_h4_det_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, tiles, tcount, order, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var y_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_acc);
        var y_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_hi);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&y_hi, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 2));
        return try finalizeHint4lDetI32(y_acc, y_hi, y_ovf, m_rows, k_out, out_dt, s);
    }

    const kern = try getStage2ScatterKernel(gm.n_lut);
    const key = Stage2ScH4CfgKey{ .m_rows = m_rows, .max_tiles = max_tiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_sc_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 127, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 256, max_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s2_sc_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, tiles, tcount, order, scores };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y_f32 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y_f32, out_vec, 0));
    if (out_dt == .float32) return y_f32;
    defer _ = mlx.mlx_array_free(y_f32);
    var y_cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cast);
    try mlx.check(mlx.mlx_astype(&y_cast, y_f32, out_dt, s));
    return y_cast;
}

pub const PairTilesOut = struct {
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    max_ptiles: c_int,

    pub fn deinit(self: *PairTilesOut) void {
        _ = mlx.mlx_array_free(self.ptiles);
        _ = mlx.mlx_array_free(self.pcount);
    }
};

/// Pairs consecutive same-expert full-64 M-tiles on-GPU for weight-stationary paired-M (`BM=128`) NAX execution.
pub fn routePairTilesHint4l(
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    max_tiles: c_int,
    s: mlx.mlx_stream,
) !PairTilesOut {
    if (max_tiles < 1) return error.TurboNaxBadShape;
    const kern = try getRoutePairTilesKernel();
    const key = RoutePairH4CfgKey{ .max_tiles = max_tiles };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_route_pair_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const pt_sh = [_]c_int{ max_tiles, 4 };
        const pc_sh = [_]c_int{1};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pt_sh, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &pc_sh, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try g_route_pair_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ tiles, tcount };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var ptiles = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ptiles);
    var pcount = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(pcount);
    try mlx.check(mlx.mlx_vector_array_get(&ptiles, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&pcount, out_vec, 1));
    return .{ .ptiles = ptiles, .pcount = pcount, .max_ptiles = max_tiles };
}

/// Paired-M (`BM=128`) weight-stationary HINT4L-M8 Stage-1 cooperative NAX GEMM + SwiGLU + H256 + F quant.
pub fn coopGemmHint4lStage1SwigluQuantPairM(
    xq: mlx.mlx_array,
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    xs: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    rmap: mlx.mlx_array,
    total_pairs: c_int,
    max_ptiles: c_int,
    inter: c_int,
    k: c_int,
    is_mapped: bool,
    group_size: u32,
    s: mlx.mlx_stream,
) !hint8_moe_fused.QuantI8 {
    if (total_pairs < 1 or max_ptiles < 1 or inter < 256 or @rem(inter, 256) != 0 or k < 256 or @rem(k, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(w_gu) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(xs) != .float32 or mlx.mlx_array_dtype(ws_gu) != .float32) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_gu, group_size, k);
    const gs = gm.gs;
    if (gs != 16 or gm.n_lut != 256) return error.TurboNaxBadShape;

    const kern = try getStage1SwigluQuantPairMKernel();
    const key = Stage1PairMH4CfgKey{ .total_pairs = total_pairs, .max_ptiles = max_ptiles, .inter = inter, .k = k, .is_mapped = is_mapped, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s1_pairm_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const qsh = [_]c_int{ total_pairs, inter };
        const nb_inter = @divExact(inter, 256);
        const ssh = [_]c_int{ nb_inter, total_pairs };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &qsh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ssh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, nb_inter * 512, max_ptiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INTER", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "MAP", @intFromBool(is_mapped)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s1_pairm_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const rmap_use = if (is_mapped) rmap else hint8_moe.dummyRmap();
    const ins = [_]mlx.mlx_array{ xq, w_gu, ms_gu, xs, ws_gu, ptiles, pcount, rmap_use };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var act_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_q);
    var act_s = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(act_s);
    try mlx.check(mlx.mlx_vector_array_get(&act_q, out_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&act_s, out_vec, 1));
    return .{ .q = act_q, .s = act_s };
}

/// Paired-M (`BM=128`) weight-stationary HINT4L-M8 Stage-2 cooperative NAX GEMM + weighted atomic scatter-reduce -> `[m_rows, k_out]`.
pub fn coopGemmHint4lStage2ScatterPairM(
    act_q: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    act_s: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    ptiles: mlx.mlx_array,
    pcount: mlx.mlx_array,
    order: mlx.mlx_array,
    scores: mlx.mlx_array,
    total_pairs: c_int,
    max_ptiles: c_int,
    k_out: c_int,
    inter: c_int,
    m_rows: c_int,
    topk: c_int,
    group_size: u32,
    out_dt: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (total_pairs < 1 or max_ptiles < 1 or m_rows < 1 or topk < 1 or k_out < 1 or inter < 256 or @rem(inter, 256) != 0) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(act_q) != .int8 or mlx.mlx_array_dtype(w_dn) != .uint8) return error.TurboNaxBadShape;
    if (mlx.mlx_array_dtype(act_s) != .float32 or mlx.mlx_array_dtype(ws_dn) != .float32) return error.TurboNaxBadShape;
    const ord_dt = mlx.mlx_array_dtype(order);
    if (ord_dt != .uint32 and ord_dt != .int32) return error.TurboNaxBadShape;
    const sc_dt = mlx.mlx_array_dtype(scores);
    if (sc_dt != .float32 and sc_dt != .bfloat16 and sc_dt != .float16) return error.TurboNaxBadShape;
    if (out_dt != .float32 and out_dt != .bfloat16 and out_dt != .float16) return error.TurboNaxBadShape;
    const gm = try validateGroupAndMs(ms_dn, group_size, inter);
    const gs = gm.gs;
    if (gs != 16 or gm.n_lut != 256) return error.TurboNaxBadShape;

    if (hint4lDetI32Enabled()) {
        const kern = try getStage2ScatterPairMDetI32Kernel();
        const key = Stage2PairMH4CfgKey{ .m_rows = m_rows, .max_ptiles = max_ptiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut };
        _ = std.c.pthread_mutex_lock(&g_mu);
        const kcfg = g_s2_pairm_h4_det_cfgs.get(key) orelse blk_cfg: {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            errdefer {
                _ = mlx.mlx_fast_metal_kernel_config_free(c);
                _ = std.c.pthread_mutex_unlock(&g_mu);
            }
            const osh = [_]c_int{ m_rows, k_out };
            const ovf_sh = [_]c_int{1};
            const n_blocks = @divTrunc(k_out + 127, 128);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &ovf_sh, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 512, max_ptiles, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
            try g_s2_pairm_h4_det_cfgs.put(std.heap.c_allocator, key, c);
            break :blk_cfg c;
        };
        _ = std.c.pthread_mutex_unlock(&g_mu);

        const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, ptiles, pcount, order, scores };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

        var y_acc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_acc);
        var y_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_hi);
        var y_ovf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y_ovf);
        try mlx.check(mlx.mlx_vector_array_get(&y_acc, out_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&y_hi, out_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&y_ovf, out_vec, 2));
        return try finalizeHint4lDetI32(y_acc, y_hi, y_ovf, m_rows, k_out, out_dt, s);
    }

    const kern = try getStage2ScatterPairMKernel();
    const key = Stage2PairMH4CfgKey{ .m_rows = m_rows, .max_ptiles = max_ptiles, .k_out = k_out, .inter = inter, .topk = topk, .gs = gs, .n_lut = gm.n_lut };
    _ = std.c.pthread_mutex_lock(&g_mu);
    const kcfg = g_s2_pairm_h4_cfgs.get(key) orelse blk_cfg: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c);
            _ = std.c.pthread_mutex_unlock(&g_mu);
        }
        const osh = [_]c_int{ m_rows, k_out };
        const n_blocks = @divTrunc(k_out + 127, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &osh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_init_value(c, 0.0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, n_blocks * 512, max_ptiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 512, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "K", inter));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "N", k_out));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "GROUP_SIZE", gs));
        try g_s2_pairm_h4_cfgs.put(std.heap.c_allocator, key, c);
        break :blk_cfg c;
    };
    _ = std.c.pthread_mutex_unlock(&g_mu);

    const ins = [_]mlx.mlx_array{ act_q, w_dn, ms_dn, act_s, ws_dn, ptiles, pcount, order, scores };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, kcfg, s));

    var y_f32 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y_f32, out_vec, 0));
    if (out_dt == .float32) return y_f32;
    defer _ = mlx.mlx_array_free(y_f32);
    var y_cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cast);
    try mlx.check(mlx.mlx_astype(&y_cast, y_f32, out_dt, s));
    return y_cast;
}

// ── Host reference + GPU parity tests (G16 & G32) ──

fn unpackHostRow(
    w_packed: []const u8,
    ms_u64: u64,
    ms_u32: u32,
    ms_u8: []const u8,
    n_lut: u32,
    g_size: u32,
    blk_idx: usize,
    out_i8: []i8,
) void {
    for (0..256) |k_in_blk| {
        const sub: usize = k_in_blk / g_size;
        const abs_k = blk_idx * 256 + k_in_blk;
        const byte = w_packed[abs_k >> 1];
        const nib: usize = if ((abs_k & 1) == 0) (byte & 0xF) else ((byte >> 4) & 0xF);
        if (n_lut == 256) {
            const m_idx: usize = @intCast(ms_u8[blk_idx * (256 / 16) + sub]);
            out_i8[abs_k] = HINT4_LUT_G16_M8[m_idx][nib];
        } else {
            const lut = if (g_size == 16) &HINT4_LUT_G16 else &HINT4_LUT_G32;
            const m_idx: usize = if (g_size == 16)
                @intCast((ms_u64 >> @as(u6, @intCast(4 * sub))) & 0xF)
            else
                @intCast((ms_u32 >> @as(u5, @intCast(4 * sub))) & 0xF);
            out_i8[abs_k] = lut[m_idx][nib];
        }
    }
}

const Hint4MoeWeights = struct {
    w_gu: mlx.mlx_array,
    ms_gu: mlx.mlx_array,
    ws_gu: mlx.mlx_array,
    q_gu: mlx.mlx_array,
    w_dn: mlx.mlx_array,
    ms_dn: mlx.mlx_array,
    ws_dn: mlx.mlx_array,
    q_dn: mlx.mlx_array,
    host_q_gu: []i8,
    host_q_dn: []i8,
    group_size: u32,

    fn deinit(self: *Hint4MoeWeights) void {
        _ = mlx.mlx_array_free(self.w_gu);
        _ = mlx.mlx_array_free(self.ms_gu);
        _ = mlx.mlx_array_free(self.ws_gu);
        _ = mlx.mlx_array_free(self.q_gu);
        _ = mlx.mlx_array_free(self.w_dn);
        _ = mlx.mlx_array_free(self.ms_dn);
        _ = mlx.mlx_array_free(self.ws_dn);
        _ = mlx.mlx_array_free(self.q_dn);
        std.heap.c_allocator.free(self.host_q_gu);
        std.heap.c_allocator.free(self.host_q_dn);
    }
};

fn makeHint4MoeBank(n_exp: usize, n: usize, k: usize, g_size: u32, n_lut: u32, prng: *std.Random.DefaultPrng) !struct {
    w: mlx.mlx_array,
    ms: mlx.mlx_array,
    ws: mlx.mlx_array,
    q_ref: mlx.mlx_array,
    host_q: []i8,
} {
    const alloc = std.heap.c_allocator;
    const rng = prng.random();
    const nb = @divExact(k, 256);
    const total_rows = n_exp * n;

    const w_buf = try alloc.alloc(u8, total_rows * (k / 2));
    defer alloc.free(w_buf);
    for (w_buf) |*bp| bp.* = rng.int(u8);

    const ws_buf = try alloc.alloc(f32, total_rows * nb);
    defer alloc.free(ws_buf);
    for (ws_buf) |*sp| sp.* = (0.5 + rng.float(f32)) / 256.0;

    const host_q = try alloc.alloc(i8, total_rows * k);
    errdefer alloc.free(host_q);

    var ms_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ms_arr);
    if (n_lut == 256) {
        const n_ms = @divExact(k, 16);
        const ms8 = try alloc.alloc(u8, total_rows * n_ms);
        defer alloc.free(ms8);
        for (ms8) |*mp| mp.* = rng.int(u8);
        for (0..total_rows) |r| {
            const ms_r = ms8[r * n_ms ..][0..n_ms];
            for (0..nb) |g| {
                unpackHostRow(w_buf[r * (k / 2) ..][0 .. k / 2], 0, 0, ms_r, 256, g_size, g, host_q[r * k ..][0..k]);
            }
        }
        ms_arr = mlx.mlx_array_new_data(ms8.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(n_ms) }, 3, .uint8);
    } else if (g_size == 16) {
        const ms64 = try alloc.alloc(u64, total_rows * nb);
        defer alloc.free(ms64);
        for (0..total_rows) |r| {
            for (0..nb) |g| {
                const m = rng.int(u64);
                ms64[r * nb + g] = m;
                unpackHostRow(w_buf[r * (k / 2) ..][0 .. k / 2], m, 0, &.{}, 16, g_size, g, host_q[r * k ..][0..k]);
            }
        }
        ms_arr = mlx.mlx_array_new_data(ms64.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(nb) }, 3, .uint64);
    } else {
        const ms32 = try alloc.alloc(u32, total_rows * nb);
        defer alloc.free(ms32);
        for (0..total_rows) |r| {
            for (0..nb) |g| {
                const m = rng.int(u32);
                ms32[r * nb + g] = m;
                unpackHostRow(w_buf[r * (k / 2) ..][0 .. k / 2], 0, m, &.{}, 16, g_size, g, host_q[r * k ..][0..k]);
            }
        }
        ms_arr = mlx.mlx_array_new_data(ms32.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(nb) }, 3, .uint32);
    }

    const w_arr = mlx.mlx_array_new_data(w_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(k / 2) }, 3, .uint8);
    errdefer _ = mlx.mlx_array_free(w_arr);
    const ws_arr = mlx.mlx_array_new_data(ws_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(nb) }, 3, .float32);
    errdefer _ = mlx.mlx_array_free(ws_arr);
    const q_arr = mlx.mlx_array_new_data(host_q.ptr, &[_]c_int{ @intCast(n_exp), @intCast(n), @intCast(k) }, 3, .int8);
    return .{ .w = w_arr, .ms = ms_arr, .ws = ws_arr, .q_ref = q_arr, .host_q = host_q };
}

fn makeHint4MoeWeights(n_exp: usize, k_dim: usize, inter: usize, g_size: u32, n_lut: u32, seed: u64) !Hint4MoeWeights {
    var prng = std.Random.DefaultPrng.init(seed);
    const gu = try makeHint4MoeBank(n_exp, 2 * inter, k_dim, g_size, n_lut, &prng);
    errdefer {
        _ = mlx.mlx_array_free(gu.w);
        _ = mlx.mlx_array_free(gu.ms);
        _ = mlx.mlx_array_free(gu.ws);
        _ = mlx.mlx_array_free(gu.q_ref);
        std.heap.c_allocator.free(gu.host_q);
    }
    const dn = try makeHint4MoeBank(n_exp, k_dim, inter, g_size, n_lut, &prng);
    return .{
        .w_gu = gu.w,
        .ms_gu = gu.ms,
        .ws_gu = gu.ws,
        .q_gu = gu.q_ref,
        .host_q_gu = gu.host_q,
        .w_dn = dn.w,
        .ms_dn = dn.ms,
        .ws_dn = dn.ws,
        .q_dn = dn.q_ref,
        .host_q_dn = dn.host_q,
        .group_size = g_size,
    };
}

fn fillNormal(buf: []f32, seed: u64, bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*slot_p| {
        const val = rng.floatNorm(f32);
        slot_p.* = if (bf16) host.bf16Value(host.bf16Bits(val)) else val;
    }
}

fn fillRouting(inds_buf: []u32, scores_buf: []f32, m_rows: usize, topk: usize, n_exp: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..m_rows) |tok| {
        var sum_w: f32 = 0.0;
        for (0..topk) |t_idx| {
            var picked = (tok * 5 + t_idx * 3 + rng.uintLessThan(usize, n_exp)) % n_exp;
            while (true) {
                var dup = false;
                for (0..t_idx) |prev_t| {
                    if (inds_buf[tok * topk + prev_t] == @as(u32, @intCast(picked))) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) break;
                picked = (picked + 1) % n_exp;
            }
            inds_buf[tok * topk + t_idx] = @intCast(picked);
            const wt = 0.2 + rng.float(f32);
            scores_buf[tok * topk + t_idx] = wt;
            sum_w += wt;
        }
        for (0..topk) |t_idx| scores_buf[tok * topk + t_idx] /= sum_w;
    }
}

const BuiltTiles = struct {
    tiles: mlx.mlx_array,
    tcount: mlx.mlx_array,
    order: mlx.mlx_array,
    rmap: mlx.mlx_array,
    max_tiles: c_int,

    fn deinit(self: *BuiltTiles) void {
        _ = mlx.mlx_array_free(self.tiles);
        _ = mlx.mlx_array_free(self.tcount);
        _ = mlx.mlx_array_free(self.order);
        _ = mlx.mlx_array_free(self.rmap);
    }
};

fn buildSortedTiles(inds_buf: []const u32, topk: usize, n_exp: usize) !BuiltTiles {
    const alloc = std.heap.c_allocator;
    const total_pairs = inds_buf.len;

    const counts = try alloc.alloc(usize, n_exp);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (inds_buf) |ex_id| counts[ex_id] += 1;

    const offsets = try alloc.alloc(usize, n_exp);
    defer alloc.free(offsets);
    var cur: usize = 0;
    for (0..n_exp) |ex_i| {
        offsets[ex_i] = cur;
        cur += counts[ex_i];
    }

    const order_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(order_buf);
    const rmap_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(rmap_buf);

    const fill_pos = try alloc.dupe(usize, offsets);
    defer alloc.free(fill_pos);
    for (inds_buf, 0..) |ex_id, orig_pair| {
        const dst = fill_pos[ex_id];
        fill_pos[ex_id] += 1;
        order_buf[dst] = @intCast(orig_pair);
        rmap_buf[dst] = @intCast(orig_pair / topk);
    }

    var tile_count: usize = 0;
    for (counts) |cnt| tile_count += (cnt + 63) / 64;
    const tiles_buf = try alloc.alloc(u32, tile_count * 4);
    defer alloc.free(tiles_buf);
    var ti: usize = 0;
    for (0..n_exp) |ex_i| {
        const cnt = counts[ex_i];
        var off: usize = 0;
        while (off < cnt) : (off += 64) {
            tiles_buf[ti * 4 + 0] = @intCast(offsets[ex_i] + off);
            tiles_buf[ti * 4 + 1] = @intCast(ex_i);
            tiles_buf[ti * 4 + 2] = @intCast(@min(@as(usize, 64), cnt - off));
            tiles_buf[ti * 4 + 3] = 0;
            ti += 1;
        }
    }
    const tc_val = [_]u32{@intCast(tile_count)};
    const tiles_arr = mlx.mlx_array_new_data(tiles_buf.ptr, &[_]c_int{ @intCast(tile_count), 4 }, 2, .uint32);
    errdefer _ = mlx.mlx_array_free(tiles_arr);
    const tcount_arr = mlx.mlx_array_new_data(&tc_val, &[_]c_int{1}, 1, .uint32);
    errdefer _ = mlx.mlx_array_free(tcount_arr);
    const order_arr = mlx.mlx_array_new_data(order_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    errdefer _ = mlx.mlx_array_free(order_arr);
    const rmap_arr = mlx.mlx_array_new_data(rmap_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    return .{ .tiles = tiles_arr, .tcount = tcount_arr, .order = order_arr, .rmap = rmap_arr, .max_tiles = @intCast(tile_count) };
}

fn checkMaxDiff(a: mlx.mlx_array, b: mlx.mlx_array, n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !struct { max_abs: f64, rel_l2: f64 } {
    _ = s;
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    var max_abs: f64 = 0.0;
    var e2: f64 = 0.0;
    var r2: f64 = 0.0;
    for (0..n) |i| {
        const av = arrays.outAt(a, dt, i);
        const bv = arrays.outAt(b, dt, i);
        const d = @abs(av - bv);
        if (d > max_abs) max_abs = d;
        e2 += d * d;
        r2 += bv * bv;
    }
    return .{ .max_abs = max_abs, .rel_l2 = if (r2 > 0.0) @sqrt(e2 / r2) else @sqrt(e2) };
}

fn checkUnpackParity(w: mlx.mlx_array, ms: mlx.mlx_array, host_q: []const i8, n_exp: usize, n: usize, k: usize, g_size: u32, s: mlx.mlx_stream) !bool {
    const q_gpu = try unpackHint4lMoeToI8(w, ms, @intCast(n_exp), @intCast(n), @intCast(k), g_size, s);
    defer _ = mlx.mlx_array_free(q_gpu);
    var q_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_i32);
    try mlx.check(mlx.mlx_astype(&q_i32, q_gpu, .int32, s));
    try mlx.check(mlx.mlx_array_eval(q_i32));
    const ptr = mlx.mlx_array_data_int32(q_i32) orelse return error.NoHostData;
    for (host_q, 0..) |want, i| {
        if (ptr[i] != @as(i32, want)) {
            std.debug.print("hint4_moe unpack g={d} mismatch idx={d}: got={d} want={d}\n", .{ g_size, i, ptr[i], want });
            return false;
        }
    }
    return true;
}

fn diffOk(tag: []const u8, g_size: u32, m_rows: usize, out_dt: mlx.mlx_dtype, d: anytype, f32_lim: f64) bool {
    const pass = if (out_dt == .float32) d.max_abs <= f32_lim else d.rel_l2 <= 5e-3;
    if (!pass) {
        std.debug.print("hint4_moe g={d} {s} M={d} out={d}: max_abs={e:.3} rel_l2={e:.3} -> FAIL\n", .{
            g_size, tag, m_rows, @backingInt(out_dt), d.max_abs, d.rel_l2,
        });
    }
    return pass;
}

fn checkGroupCase(g_size: u32, n_lut: u32, m_dec: usize, m_pre: usize, n_exp: usize, k_dim: usize, inter: usize, topk: usize, out_dt: mlx.mlx_dtype, seed: u64, s: mlx.mlx_stream) !bool {
    const root = @import("../root.zig");
    const alloc = std.heap.c_allocator;
    var weights = try makeHint4MoeWeights(n_exp, k_dim, inter, g_size, n_lut, seed);
    defer weights.deinit();

    // 1. Bit-exact GPU unpack parity
    if (!(try checkUnpackParity(weights.w_gu, weights.ms_gu, weights.host_q_gu, n_exp, 2 * inter, k_dim, g_size, s))) return false;
    if (!(try checkUnpackParity(weights.w_dn, weights.ms_dn, weights.host_q_dn, n_exp, k_dim, inter, g_size, s))) return false;

    // 2. Decode Stage-1 + Stage-2 weighted sum parity
    {
        const total_pairs = m_dec * topk;
        const x_buf = try alloc.alloc(f32, m_dec * k_dim);
        defer alloc.free(x_buf);
        fillNormal(x_buf, seed + 17, false);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_dec, topk, n_exp, seed + 29);

        const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_arr);
        const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, s);
        defer _ = mlx.mlx_array_free(x_rot);
        const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(inds_arr);
        const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
        defer _ = mlx.mlx_array_free(scores_arr);

        const y1_got = try moeGemvHint4lB256(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_got);
        const y1_ref = try hint8_moe.moeGemvB256(x_rot, weights.q_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_ref);
        const d1 = try checkMaxDiff(y1_got, y1_ref, total_pairs * 2 * inter, out_dt, s);
        if (!diffOk("decode Stage1", g_size, m_dec, out_dt, d1, 1e-4)) return false;

        const act_rot = try hint8_moe_fused.swigluRotHint8(y1_ref, .float32, s);
        defer _ = mlx.mlx_array_free(act_rot);
        const y2_got = try moeGemvHint4lStage2WeightedSum(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_got);
        const y2_ref = try hint8_moe_fused.moeGemvStage2WeightedSum(act_rot, weights.q_dn, weights.ws_dn, inds_arr, scores_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), out_dt, s);
        defer _ = mlx.mlx_array_free(y2_ref);
        const d2 = try checkMaxDiff(y2_got, y2_ref, m_dec * k_dim, out_dt, s);
        if (!diffOk("decode Stage2 wsum", g_size, m_dec, out_dt, d2, 1e-4)) return false;

        if (m_dec >= 4) {
            var grp = try hint8_moe_fused.moeGroupSmallM(inds_arr, @intCast(total_pairs), @intCast(n_exp), s);
            defer grp.deinit();
            const yg1 = try moeGroupedGemvHint4lB256(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, &grp, null, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, g_size, out_dt, s);
            defer _ = mlx.mlx_array_free(yg1);
            const dg1 = try checkMaxDiff(yg1, y1_ref, total_pairs * 2 * inter, out_dt, s);
            if (!diffOk("grouped decode Stage1", g_size, m_dec, out_dt, dg1, 1e-4)) return false;

            const yg2p = try moeGroupedGemvHint4lB256(act_rot, weights.w_dn, weights.ms_dn, weights.ws_dn, &grp, scores_arr, @intCast(total_pairs), @intCast(k_dim), @intCast(inter), @intCast(topk), false, g_size, out_dt, s);
            defer _ = mlx.mlx_array_free(yg2p);
            const yg2 = try hint8_moe_fused.moeSumTopK(yg2p, @intCast(m_dec), @intCast(k_dim), @intCast(topk), out_dt, s);
            defer _ = mlx.mlx_array_free(yg2);
            const dg2 = try checkMaxDiff(yg2, y2_ref, m_dec * k_dim, out_dt, s);
            if (!diffOk("grouped decode Stage2", g_size, m_dec, out_dt, dg2, 1e-4)) return false;
        }
    }

    // 3. Prefill coop GEMM + Stage2 Scatter parity
    {
        const total_pairs = m_pre * topk;
        const x_buf = try alloc.alloc(f32, m_pre * k_dim);
        defer alloc.free(x_buf);
        fillNormal(x_buf, seed + 51, true);
        const inds_buf = try alloc.alloc(u32, total_pairs);
        defer alloc.free(inds_buf);
        const scores_buf = try alloc.alloc(f32, total_pairs);
        defer alloc.free(scores_buf);
        fillRouting(inds_buf, scores_buf, m_pre, topk, n_exp, seed + 67);

        var bt = try buildSortedTiles(inds_buf, topk, n_exp);
        defer bt.deinit();

        const x_f32 = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_pre), @intCast(k_dim) }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_f32);
        var x_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_bf16);
        try mlx.check(mlx.mlx_astype(&x_bf16, x_f32, .bfloat16, s));

        const fmt_k = bf64.Format.hint8(k_dim).?;
        var xq_in = try root.quantizeI8(x_bf16, fmt_k, .x, s);
        defer xq_in.deinit();
        const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_pre), @intCast(topk) }, 2, .float32);
        defer _ = mlx.mlx_array_free(scores_arr);

        const y1_got = try coopGemmHint4lB256(xq_in.q, weights.w_gu, weights.ms_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(2 * inter), @intCast(k_dim), true, g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_got);
        const y1_ref = try hint8_moe.coopGemmB256(xq_in.q, weights.q_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(2 * inter), @intCast(k_dim), true, out_dt, s);
        defer _ = mlx.mlx_array_free(y1_ref);
        const d1 = try checkMaxDiff(y1_got, y1_ref, total_pairs * 2 * inter, out_dt, s);
        if (!diffOk("prefill coop Stage1", g_size, m_pre, out_dt, d1, 1e-5)) return false;

        const fmt_i = bf64.Format.hint8(inter).?;
        var q_act = try hint8_moe_fused.swigluQuantHint8(y1_ref, fmt_i, s);
        defer q_act.deinit();

        const y2_got = try coopGemmHint4lStage2ScatterB256(q_act.q, weights.w_dn, weights.ms_dn, q_act.s, weights.ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_pre), @intCast(topk), g_size, out_dt, s);
        defer _ = mlx.mlx_array_free(y2_got);
        const y2_ref = try hint8_moe_fused.coopGemmStage2ScatterB256(q_act.q, weights.q_dn, q_act.s, weights.ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_pre), @intCast(topk), out_dt, s);
        defer _ = mlx.mlx_array_free(y2_ref);
        const d2 = try checkMaxDiff(y2_got, y2_ref, m_pre * k_dim, out_dt, s);
        if (!diffOk("prefill Stage2 scatter", g_size, m_pre, out_dt, d2, 2e-4)) return false;

        if (out_dt == .bfloat16) {
            var qa4_fus = try coopGemmHint4lStage1SwigluQuantB256(xq_in.q, weights.w_gu, weights.ms_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, g_size, s);
            defer qa4_fus.deinit();
            var qa8_ref = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq_in.q, weights.q_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
            defer qa8_ref.deinit();
            const ds = try checkMaxDiff(qa4_fus.s, qa8_ref.s, (inter / 256) * total_pairs, .float32, s);
            var fq_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fq_f);
            var rq_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rq_f);
            try mlx.check(mlx.mlx_astype(&fq_f, qa4_fus.q, .float32, s));
            try mlx.check(mlx.mlx_astype(&rq_f, qa8_ref.q, .float32, s));
            const dq = try checkMaxDiff(fq_f, rq_f, total_pairs * inter, .float32, s);
            if (dq.max_abs > 1.0 or ds.max_abs > 1e-4) {
                std.debug.print("hint4_moe Stage1SwigluQuant parity G={d} M={d}: max_q_diff={e:.3} max_s_diff={e:.3} -> FAIL\n", .{ g_size, m_pre, dq.max_abs, ds.max_abs });
                return false;
            }
        }

        if (n_lut == 256) {
            var pt = try routePairTilesHint4l(bt.tiles, bt.tcount, bt.max_tiles, s);
            defer pt.deinit();

            const y2_pm = try coopGemmHint4lStage2ScatterPairM(q_act.q, weights.w_dn, weights.ms_dn, q_act.s, weights.ws_dn, pt.ptiles, pt.pcount, bt.order, scores_arr, @intCast(total_pairs), pt.max_ptiles, @intCast(k_dim), @intCast(inter), @intCast(m_pre), @intCast(topk), g_size, out_dt, s);
            defer _ = mlx.mlx_array_free(y2_pm);
            const d2p = try checkMaxDiff(y2_pm, y2_ref, m_pre * k_dim, out_dt, s);
            if (!diffOk("prefill Stage2 scatter PairM", g_size, m_pre, out_dt, d2p, 2e-4)) return false;

            if (out_dt == .bfloat16) {
                var qa4_pm = try coopGemmHint4lStage1SwigluQuantPairM(xq_in.q, weights.w_gu, weights.ms_gu, xq_in.s, weights.ws_gu, pt.ptiles, pt.pcount, bt.rmap, @intCast(total_pairs), pt.max_ptiles, @intCast(inter), @intCast(k_dim), true, g_size, s);
                defer qa4_pm.deinit();
                var qa8_ref2 = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq_in.q, weights.q_gu, xq_in.s, weights.ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
                defer qa8_ref2.deinit();
                const ds_pm = try checkMaxDiff(qa4_pm.s, qa8_ref2.s, (inter / 256) * total_pairs, .float32, s);
                var pq_f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pq_f);
                var rq_f2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rq_f2);
                try mlx.check(mlx.mlx_astype(&pq_f, qa4_pm.q, .float32, s));
                try mlx.check(mlx.mlx_astype(&rq_f2, qa8_ref2.q, .float32, s));
                const dq_pm = try checkMaxDiff(pq_f, rq_f2, total_pairs * inter, .float32, s);
                if (dq_pm.max_abs > 1.0 or ds_pm.max_abs > 1e-4) {
                    std.debug.print("hint4_moe Stage1SwigluQuantPairM parity G={d} M={d}: max_q_diff={e:.3} max_s_diff={e:.3} -> FAIL\n", .{ g_size, m_pre, dq_pm.max_abs, ds_pm.max_abs });
                    return false;
                }
            }
        }
    }

    return true;
}

fn sliceRowsContig(src: mlx.mlx_array, start_row: usize, end_row: usize, cols: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    var sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sl);
    try mlx.check(mlx.mlx_slice(
        &sl,
        src,
        &[_]c_int{ @intCast(start_row), 0 },
        2,
        &[_]c_int{ @intCast(end_row), @intCast(cols) },
        2,
        &[_]c_int{ 1, 1 },
        2,
        s,
    ));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, sl, false, s));
    return out;
}

fn checkSharedDecodeCase(
    g_size: u32,
    n_lut: u32,
    m_dec: usize,
    n_exp: usize,
    k_dim: usize,
    inter: usize,
    topk: usize,
    out_dt: mlx.mlx_dtype,
    seed: u64,
    s: mlx.mlx_stream,
) !bool {
    const alloc = std.heap.c_allocator;
    var weights = try makeHint4MoeWeights(n_exp, k_dim, inter, g_size, n_lut, seed);
    defer weights.deinit();

    const total_pairs = m_dec * topk;
    const x_buf = try alloc.alloc(f32, m_dec * k_dim);
    defer alloc.free(x_buf);
    fillNormal(x_buf, seed + 19, false);
    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_dec, topk, n_exp, seed + 31);

    var prng = std.Random.DefaultPrng.init(seed + 43);
    const rng = prng.random();
    const w_sgu_buf = try alloc.alloc(i8, (2 * inter) * k_dim);
    defer alloc.free(w_sgu_buf);
    for (w_sgu_buf) |*p| p.* = @intCast(@as(i32, rng.intRangeAtMost(i8, -120, 120)));
    const ws_sgu_buf = try alloc.alloc(f32, (k_dim / 256) * (2 * inter));
    defer alloc.free(ws_sgu_buf);
    for (ws_sgu_buf) |*p| p.* = 0.002 + 0.004 * rng.float(f32);

    const w_sdn_buf = try alloc.alloc(i8, k_dim * inter);
    defer alloc.free(w_sdn_buf);
    for (w_sdn_buf) |*p| p.* = @intCast(@as(i32, rng.intRangeAtMost(i8, -120, 120)));
    const ws_sdn_buf = try alloc.alloc(f32, (inter / 256) * k_dim);
    defer alloc.free(ws_sdn_buf);
    for (ws_sdn_buf) |*p| p.* = 0.002 + 0.004 * rng.float(f32);

    const gate_buf = try alloc.alloc(f32, m_dec);
    defer alloc.free(gate_buf);
    for (gate_buf) |*p| p.* = -1.5 + 3.0 * rng.float(f32);

    const x_arr = mlx.mlx_array_new_data(x_buf.ptr, &[_]c_int{ @intCast(m_dec), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const x_rot = try hint8_gemv.rotateHint8(x_arr, 256, .float32, s);
    defer _ = mlx.mlx_array_free(x_rot);
    const inds_arr = mlx.mlx_array_new_data(inds_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inds_arr);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{@intCast(total_pairs)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    const w_sgu_arr = mlx.mlx_array_new_data(w_sgu_buf.ptr, &[_]c_int{ @intCast(2 * inter), @intCast(k_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sgu_arr);
    const ws_sgu_arr = mlx.mlx_array_new_data(ws_sgu_buf.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(2 * inter) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sgu_arr);
    const w_sdn_arr = mlx.mlx_array_new_data(w_sdn_buf.ptr, &[_]c_int{ @intCast(k_dim), @intCast(inter) }, 2, .int8);
    defer _ = mlx.mlx_array_free(w_sdn_arr);
    const ws_sdn_arr = mlx.mlx_array_new_data(ws_sdn_buf.ptr, &[_]c_int{ @intCast(inter / 256), @intCast(k_dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(ws_sdn_arr);
    const gate_arr = mlx.mlx_array_new_data(gate_buf.ptr, &[_]c_int{ @intCast(m_dec), 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(gate_arr);

    const y1_all = try moeGemvHint4lB256WithShared(x_rot, weights.w_gu, weights.ms_gu, weights.ws_gu, inds_arr, w_sgu_arr, ws_sgu_arr, @intCast(m_dec), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), g_size, out_dt, s);
    defer _ = mlx.mlx_array_free(y1_all);

    const y1_routed_got = try sliceRowsContig(y1_all, 0, total_pairs, 2 * inter, s);
    defer _ = mlx.mlx_array_free(y1_routed_got);
    const y1_routed_ref = try hint8_moe.moeGemvB256(x_rot, weights.q_gu, weights.ws_gu, inds_arr, @intCast(total_pairs), @intCast(2 * inter), @intCast(k_dim), @intCast(topk), true, out_dt, s);
    defer _ = mlx.mlx_array_free(y1_routed_ref);
    const d1r = try checkMaxDiff(y1_routed_got, y1_routed_ref, total_pairs * 2 * inter, out_dt, s);
    if (!diffOk("decode Stage1+shared routed", g_size, m_dec, out_dt, d1r, 1e-4)) return false;

    const y1_shared_got = try sliceRowsContig(y1_all, total_pairs, total_pairs + m_dec, 2 * inter, s);
    defer _ = mlx.mlx_array_free(y1_shared_got);
    const y1_shared_ref = try hint8_gemv.gemvHint8PreRotated(x_rot, w_sgu_arr, ws_sgu_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(y1_shared_ref);
    const d1s = try checkMaxDiff(y1_shared_got, y1_shared_ref, m_dec * 2 * inter, out_dt, s);
    if (!diffOk("decode Stage1+shared shared", g_size, m_dec, out_dt, d1s, 1e-4)) return false;

    const act_rot_all = try hint8_moe_fused.swigluRotHint8(y1_all, .float32, s);
    defer _ = mlx.mlx_array_free(act_rot_all);
    const y2_got = try moeGemvHint4lStage2WeightedSumInlineShared(act_rot_all, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, w_sdn_arr, ws_sdn_arr, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), g_size, out_dt, s);
    defer _ = mlx.mlx_array_free(y2_got);

    const act_rot_routed = try sliceRowsContig(act_rot_all, 0, total_pairs, inter, s);
    defer _ = mlx.mlx_array_free(act_rot_routed);
    const act_rot_shared = try sliceRowsContig(act_rot_all, total_pairs, total_pairs + m_dec, inter, s);
    defer _ = mlx.mlx_array_free(act_rot_shared);

    const sh_dn_ref = try hint8_gemv.gemvHint8PreRotated(act_rot_shared, w_sdn_arr, ws_sdn_arr, out_dt, s);
    defer _ = mlx.mlx_array_free(sh_dn_ref);
    const y2_ref = try moeGemvHint4lStage2WeightedSumShared(act_rot_routed, weights.w_dn, weights.ms_dn, weights.ws_dn, inds_arr, scores_arr, sh_dn_ref, gate_arr, @intCast(m_dec), @intCast(k_dim), @intCast(inter), @intCast(topk), g_size, out_dt, s);
    defer _ = mlx.mlx_array_free(y2_ref);

    const d2 = try checkMaxDiff(y2_got, y2_ref, m_dec * k_dim, out_dt, s);
    if (!diffOk("decode Stage2 inline shared", g_size, m_dec, out_dt, d2, 1e-4)) return false;

    return true;
}

/// The GPU suite's entry point (`src/tests.zig`): `runParityTests` on the default GPU stream.
pub fn suiteParity() !void {
    return runParityTests(mlx.gpuStream());
}

/// Runs parity tests for HINT4L-G16 (`uint64` mscales) and HINT4L-G32 (`uint32` mscales)
/// against host LUT unpack + unpacked HINT8 kernels across unpack, decode GEMV, Stage2 wsum,
/// prefill cooperative NAX GEMM, and Stage2 atomic scatter-reduce.
pub fn runParityTests(s: mlx.mlx_stream) !void {
    if (!sdk.mlx_device.naxAvailable()) return error.SkipZigTest;
    var ok = true;
    const cases = [_]struct { gs: u32, n_lut: u32 }{
        .{ .gs = 16, .n_lut = 16 },
        .{ .gs = 32, .n_lut = 16 },
        .{ .gs = 16, .n_lut = 256 },
    };
    for (cases) |cs| {
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |out_dt| {
            const sb: u64 = @as(u64, cs.gs) + @as(u64, cs.n_lut) * 17;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 1, 64, 16, 512, 512, 8, out_dt, 0x4A00 + sb, s)) and ok;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 4, 32, 16, 2048, 512, 8, out_dt, 0x4B00 + sb, s)) and ok;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 8, 16, 12, 512, 512, 8, out_dt, 0x4C00 + sb, s)) and ok;
            ok = (try checkGroupCase(cs.gs, cs.n_lut, 16, 16, 16, 2048, 512, 8, out_dt, 0x4D00 + sb, s)) and ok;
            for ([_]usize{ 1, 3, 4, 8 }) |m_sh| {
                ok = (try checkSharedDecodeCase(cs.gs, cs.n_lut, m_sh, 12, 512, 512, 8, out_dt, 0x5A00 + sb + m_sh * 31, s)) and ok;
            }
            if (cs.n_lut == 256) {
                ok = (try checkGroupCase(cs.gs, cs.n_lut, 1, 180, 8, 512, 512, 8, out_dt, 0x4E00 + sb, s)) and ok;
            }
        }
    }
    if (std.c.getenv("QWEN4_ROOFLINE")) |rf| {
        if (rf[0] == '1') {
            try runPairMRooflineBench(s);
        }
    }
    std.debug.print("gpu-nax hint4_moe: unpack, decode GEMV, Stage2 wsum, prefill coop NAX & scatter parity (G16, G32 & G16-M8) -> {s}\n", .{
        if (ok) "ok" else "FAIL",
    });
    if (!ok) return error.ParityTestFailed;
}

fn runPairMRooflineBench(s: mlx.mlx_stream) !void {
    const alloc = std.heap.c_allocator;
    const m_seq: usize = 8192;
    const n_exp: usize = 256;
    const topk: usize = 8;
    const inter: usize = 512;
    const k_dim: usize = 2048;
    const total_pairs = m_seq * topk;

    var prng = std.Random.DefaultPrng.init(0x517cc1b727220a95);
    const w_gu_buf = try alloc.alloc(u8, n_exp * (2 * inter) * (k_dim / 2));
    defer alloc.free(w_gu_buf);
    prng.fill(w_gu_buf);
    const ms_gu_buf = try alloc.alloc(u8, n_exp * (2 * inter) * (k_dim / 16));
    defer alloc.free(ms_gu_buf);
    prng.fill(ms_gu_buf);
    const ws_gu_buf = try alloc.alloc(f32, n_exp * (2 * inter) * (k_dim / 256));
    defer alloc.free(ws_gu_buf);
    @memset(ws_gu_buf, 0.01);

    const w_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 2));
    defer alloc.free(w_dn_buf);
    prng.fill(w_dn_buf);
    const ms_dn_buf = try alloc.alloc(u8, n_exp * k_dim * (inter / 16));
    defer alloc.free(ms_dn_buf);
    prng.fill(ms_dn_buf);
    const ws_dn_buf = try alloc.alloc(f32, n_exp * k_dim * (inter / 256));
    defer alloc.free(ws_dn_buf);
    @memset(ws_dn_buf, 0.01);

    const xq_buf = try alloc.alloc(i8, m_seq * k_dim);
    defer alloc.free(xq_buf);
    prng.fill(std.mem.sliceAsBytes(xq_buf));
    const xs_buf = try alloc.alloc(f32, (k_dim / 256) * m_seq);
    defer alloc.free(xs_buf);
    @memset(xs_buf, 0.02);

    const inds_buf = try alloc.alloc(u32, total_pairs);
    defer alloc.free(inds_buf);
    const scores_buf = try alloc.alloc(f32, total_pairs);
    defer alloc.free(scores_buf);
    fillRouting(inds_buf, scores_buf, m_seq, topk, n_exp, 0x8192);
    var bt = try buildSortedTiles(inds_buf, topk, n_exp);
    defer bt.deinit();

    const w_gu = mlx.mlx_array_new_data(w_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_gu);
    const ms_gu = mlx.mlx_array_new_data(ms_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 16) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(ms_gu);
    const ws_gu = mlx.mlx_array_new_data(ws_gu_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_gu);

    const w_dn = mlx.mlx_array_new_data(w_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 2) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(w_dn);
    const ms_dn = mlx.mlx_array_new_data(ms_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 16) }, 3, .uint8);
    defer _ = mlx.mlx_array_free(ms_dn);
    const ws_dn = mlx.mlx_array_new_data(ws_dn_buf.ptr, &[_]c_int{ @intCast(n_exp), @intCast(k_dim), @intCast(inter / 256) }, 3, .float32);
    defer _ = mlx.mlx_array_free(ws_dn);

    const xq = mlx.mlx_array_new_data(xq_buf.ptr, &[_]c_int{ @intCast(m_seq), @intCast(k_dim) }, 2, .int8);
    defer _ = mlx.mlx_array_free(xq);
    const xs = mlx.mlx_array_new_data(xs_buf.ptr, &[_]c_int{ @intCast(k_dim / 256), @intCast(m_seq) }, 2, .float32);
    defer _ = mlx.mlx_array_free(xs);
    const scores_arr = mlx.mlx_array_new_data(scores_buf.ptr, &[_]c_int{ @intCast(m_seq), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(scores_arr);

    const eval_inputs = [_]mlx.mlx_array{ w_gu, ms_gu, ws_gu, w_dn, ms_dn, ws_dn, xq, xs, scores_arr, bt.tiles, bt.tcount, bt.order, bt.rmap };
    const ev_in = mlx.mlx_vector_array_new_data(&eval_inputs, eval_inputs.len);
    try mlx.check(mlx.mlx_eval(ev_in));
    _ = mlx.mlx_vector_array_free(ev_in);

    const nowMs = struct {
        fn get() f64 {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.MONOTONIC, &ts);
            return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
        }
    }.get;

    const iters: usize = 5;
    for (0..2) |_| {
        const q_gu_u = try unpackHint4lMoeToI8(w_gu, ms_gu, @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim), 16, s);
        var qa_u = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq, q_gu_u, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
        _ = mlx.mlx_array_free(q_gu_u);
        const q_dn_u = try unpackHint4lMoeToI8(w_dn, ms_dn, @intCast(n_exp), @intCast(k_dim), @intCast(inter), 16, s);
        const y_u = try hint8_moe_fused.coopGemmStage2ScatterB256(qa_u.q, q_dn_u, qa_u.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), .bfloat16, s);
        _ = mlx.mlx_array_free(q_dn_u);
        qa_u.deinit();
        try mlx.check(mlx.mlx_array_eval(y_u));
        _ = mlx.mlx_array_free(y_u);
    }
    const t0 = nowMs();
    for (0..iters) |_| {
        const q_gu_u = try unpackHint4lMoeToI8(w_gu, ms_gu, @intCast(n_exp), @intCast(2 * inter), @intCast(k_dim), 16, s);
        var qa_u = try hint8_moe_fused.coopGemmStage1SwigluQuantB256(xq, q_gu_u, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, s);
        _ = mlx.mlx_array_free(q_gu_u);
        const q_dn_u = try unpackHint4lMoeToI8(w_dn, ms_dn, @intCast(n_exp), @intCast(k_dim), @intCast(inter), 16, s);
        const y_u = try hint8_moe_fused.coopGemmStage2ScatterB256(qa_u.q, q_dn_u, qa_u.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), .bfloat16, s);
        _ = mlx.mlx_array_free(q_dn_u);
        qa_u.deinit();
        try mlx.check(mlx.mlx_array_eval(y_u));
        _ = mlx.mlx_array_free(y_u);
    }
    const unpack_h8_ms = (nowMs() - t0) / @as(f64, @floatFromInt(iters));

    for (0..2) |_| {
        var qa_1 = try coopGemmHint4lStage1SwigluQuantB256(xq, w_gu, ms_gu, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_1 = try coopGemmHint4lStage2ScatterB256(qa_1.q, w_dn, ms_dn, qa_1.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_1));
        _ = mlx.mlx_array_free(y_1);
        qa_1.deinit();
    }
    const t1 = nowMs();
    for (0..iters) |_| {
        var qa_1 = try coopGemmHint4lStage1SwigluQuantB256(xq, w_gu, ms_gu, xs, ws_gu, bt.tiles, bt.tcount, bt.rmap, @intCast(total_pairs), bt.max_tiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_1 = try coopGemmHint4lStage2ScatterB256(qa_1.q, w_dn, ms_dn, qa_1.s, ws_dn, bt.tiles, bt.tcount, bt.order, scores_arr, @intCast(total_pairs), bt.max_tiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_1));
        _ = mlx.mlx_array_free(y_1);
        qa_1.deinit();
    }
    const inline_1m_ms = (nowMs() - t1) / @as(f64, @floatFromInt(iters));

    for (0..2) |_| {
        var pt = try routePairTilesHint4l(bt.tiles, bt.tcount, bt.max_tiles, s);
        var qa_2 = try coopGemmHint4lStage1SwigluQuantPairM(xq, w_gu, ms_gu, xs, ws_gu, pt.ptiles, pt.pcount, bt.rmap, @intCast(total_pairs), pt.max_ptiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_2 = try coopGemmHint4lStage2ScatterPairM(qa_2.q, w_dn, ms_dn, qa_2.s, ws_dn, pt.ptiles, pt.pcount, bt.order, scores_arr, @intCast(total_pairs), pt.max_ptiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_2));
        _ = mlx.mlx_array_free(y_2);
        qa_2.deinit();
        pt.deinit();
    }
    const t2 = nowMs();
    for (0..iters) |_| {
        var pt = try routePairTilesHint4l(bt.tiles, bt.tcount, bt.max_tiles, s);
        var qa_2 = try coopGemmHint4lStage1SwigluQuantPairM(xq, w_gu, ms_gu, xs, ws_gu, pt.ptiles, pt.pcount, bt.rmap, @intCast(total_pairs), pt.max_ptiles, @intCast(inter), @intCast(k_dim), true, 16, s);
        const y_2 = try coopGemmHint4lStage2ScatterPairM(qa_2.q, w_dn, ms_dn, qa_2.s, ws_dn, pt.ptiles, pt.pcount, bt.order, scores_arr, @intCast(total_pairs), pt.max_ptiles, @intCast(k_dim), @intCast(inter), @intCast(m_seq), @intCast(topk), 16, .bfloat16, s);
        try mlx.check(mlx.mlx_array_eval(y_2));
        _ = mlx.mlx_array_free(y_2);
        qa_2.deinit();
        pt.deinit();
    }
    const inline_2m_ms = (nowMs() - t2) / @as(f64, @floatFromInt(iters));

    std.debug.print("[moe-pairm-bench] S=8192: unpack+H8={d:.3}ms inline_1m={d:.3}ms inline_2m={d:.3}ms\n", .{
        unpack_h8_ms, inline_1m_ms, inline_2m_ms,
    });
}
