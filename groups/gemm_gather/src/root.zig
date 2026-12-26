// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 Package C KGDAG Kernel Group (`turbonax_gemm_gather`).
//!
//! Exports fail-closed Quicksilver CBC runtime dispatchers for:
//!   - `narrow` (`NarrowGemmN32Core`): 32-column BF16 NAX GEMM
//!   - `mlx_gemm` (`MlxGemmNtCore`): MLX-exact NAX NT GEMM (single & BK-blocked)
//!   - `decoded_gather` (`DecodedGather{,Gu}Core`): pluggable-decoder gathered MoE NAX GEMM
//!   - `gather_qmm` (`GatherQmm{TileScan,SegDb,Staged}Core`): gathered MoE QMM across affine 2/3/4/8-bit, MXFP4, NVFP4

pub const common = @import("common.zig");
pub const graphs = @import("graphs.zig");
pub const narrow = @import("narrow.zig");
pub const mlx_gemm = @import("mlx_gemm.zig");
pub const decoded_gather = @import("decoded_gather.zig");
pub const gather_qmm = @import("gather_qmm.zig");

pub const encodeNarrowGemmN32 = narrow.encodeNarrowGemmN32;
pub const encodeMlxGemmNt = mlx_gemm.encodeMlxGemmNt;
pub const encodeDecodedGather = decoded_gather.encodeDecodedGather;
pub const encodeDecodedGatherGu = decoded_gather.encodeDecodedGatherGu;
pub const encodeTileScan = gather_qmm.encodeTileScan;
pub const encodeGatherQmm = gather_qmm.encodeGatherQmm;
pub const encodeGatherQmmPaired = gather_qmm.encodeGatherQmmPaired;
pub const encodeGatherQmmStaged = gather_qmm.encodeGatherQmmStaged;
pub const encodeGatherQmmStagedPaired = gather_qmm.encodeGatherQmmStagedPaired;

test {
    _ = graphs;
    _ = narrow;
    _ = mlx_gemm;
    _ = decoded_gather;
    _ = gather_qmm;
    _ = @import("refusal_parity_test.zig");
}
