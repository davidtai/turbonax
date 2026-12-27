//! The Metal texts (src/kernels/), embedded by name. Every Metal text is a .metal file; Zig only writes the `#define`
//! lines of a config in front of one.

/// The header of every kernel: Apple's tensor ops (MetalPerformancePrimitives) and the held-element rule (src/mpp.metal).
pub const header = @embedFile("mpp_metal");
/// The library's GEMM (src/root.zig).
pub const gemm = @embedFile("kernels/gemm.metal");
/// The split-K pass (src/root.zig).
pub const reduce = @embedFile("kernels/reduce.metal");
/// The int8 formats' quantizer (src/root.zig `quantizeI8`).
pub const quant = @embedFile("w8a8/w8a8_quant.metal");
/// The retrofit converter of expert banks (src/w8a8/hint8_convert.zig `convertBank`).
pub const convert_bank = @embedFile("w8a8/hint8_convert_bank.metal");
/// The retrofit converter of linears (src/w8a8/hint8_convert.zig `convertLinear`).
pub const convert_linear = @embedFile("w8a8/hint8_convert_linear.metal");
