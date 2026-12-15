//! Qwen4-specific fused Metal/NAX kernels (4-stream Hyper-Connections, GDN/Attn H256 epilogues).

pub const hc = @import("hc.zig");
pub const epilogue = @import("epilogue.zig");
pub const ple = @import("ple.zig");
pub const gdn_chunk = @import("gdn_chunk.zig");
pub const q4_gemv = @import("q4_gemv.zig");
