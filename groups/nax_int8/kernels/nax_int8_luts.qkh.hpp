// SPDX-License-Identifier: Apache-2.0
// Portable lookup tables for HINT4M (group-32) and lossless OCP MXFP4 E2M1 x 2 -> int8.
// Guarded so they coexist cleanly once upstream qs_kernel.h defines the same symbols.

#ifndef QS_HINT4_LUT_G16_DEFINED
#define QS_HINT4_LUT_G16_DEFINED 1
#if defined(__METAL_VERSION__)
constant int8_t qs_hint4_lut_g16[256] = {
#else
static constexpr qs_i8 qs_hint4_lut_g16[256] = {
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
#endif

#ifndef QS_HINT4_LUT_G32_DEFINED
#define QS_HINT4_LUT_G32_DEFINED 1
#if defined(__METAL_VERSION__)
constant int8_t qs_hint4_lut_g32[256] = {
#else
static constexpr qs_i8 qs_hint4_lut_g32[256] = {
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
#endif

#ifndef QS_MXFP4_E2M1_X2_I8_DEFINED
#define QS_MXFP4_E2M1_X2_I8_DEFINED 1
#if defined(__METAL_VERSION__)
constant int8_t qs_mxfp4_e2m1_x2_i8[16] = {
#else
static constexpr qs_i8 qs_mxfp4_e2m1_x2_i8[16] = {
#endif
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
#endif

// 256-entry packed byte -> 2 x int8 (2 * E2M1) lookup table (512B in constant cache).
// Entry b = (hi << 4) | lo stores little-endian ushort:
//   low byte  (bits 0..7)  = (uint8_t)qs_mxfp4_e2m1_x2_i8[lo]
//   high byte (bits 8..15) = (uint8_t)qs_mxfp4_e2m1_x2_i8[hi]
// Decodes both nibbles of a packed MXFP4 byte in one lookup with zero shift/mask ALU.
#ifndef QS_MXFP4_BYTE_TO_I8X2_DEFINED
#define QS_MXFP4_BYTE_TO_I8X2_DEFINED 1
#if defined(__METAL_VERSION__)
constant ushort qs_mxfp4_byte_to_i8x2[256] = {
#else
static constexpr qs_u16 qs_mxfp4_byte_to_i8x2[256] = {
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
#endif
