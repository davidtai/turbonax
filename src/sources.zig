//! The Metal texts (src/kernels/), embedded by name. Every Metal text is a .metal file; Zig only writes the `#define`
//! lines of a config in front of one.

/// The header of every kernel: Apple's tensor ops (MetalPerformancePrimitives).
pub const header = @embedFile("kernels/header.metal");
/// The library's GEMM (src/root.zig).
pub const gemm = @embedFile("kernels/gemm.metal");
/// The split-K pass (src/root.zig).
pub const reduce = @embedFile("kernels/reduce.metal");
/// The format sweep's GEMM (src/sweep.zig).
pub const sat_gemm = @embedFile("kernels/sat_gemm.metal");
/// The compute-only ceiling (src/sweep.zig).
pub const sat_peak = @embedFile("kernels/sat_peak.metal");
