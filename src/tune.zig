//! The tuning table: the kernel config each GEMM call takes, keyed by machine, operand kind and shape. The rows come
//! from a consumer's slot-shape bench, which prints one `TUNE` line a (kind, N, K, rows) with its best checked config;
//! a row is added here by hand from such a line, with the run it came from named in its comment.
//!
//! The machine key is the GPU architecture string MLX reports (`applegpu_g17d`, ...). `pick` takes, in order:
//!   1. the row of this machine, kind, N and K with the largest `m_min` at or below the call's rows;
//!   2. this machine's default row for the kind (N = K = 0), the same way;
//!   3. `fallback` (any NAX machine without rows).

const std = @import("std");

/// The operand kinds of the library's GEMM.
pub const Kind = enum { int8, bf16 };

/// One kernel config (src/kernels/gemm.metal's defines).
pub const Config = struct {
    /// 0: device tensors with the library's K loop; 1: a K loop of `bk`-deep slices.
    mode: c_int = 0,
    bm: c_int,
    bn: c_int,
    nsg: c_int,
    /// MODE 1's slice depth (K must be a multiple of it); unused by MODE 0.
    bk: c_int = 64,
    /// Tile groups (or blocks) of 2^swz.
    swz: c_int = 3,
    /// Blocks of 2^swz x 2^swz tiles instead of groups of 2^swz tile rows.
    two: bool = false,
    /// Split-K: K cut into `split` slices, the threadgroups slice-major (every tile of slice 0, then of slice 1, ...),
    /// each slice's sums stored apart, then one pass adds the slices and applies the epilogue. int8 sums add exactly in
    /// int32, so the bits do not change; bf16's f32 sums change order. 1: no split.
    split: c_int = 1,
};

pub const Row = struct {
    arch: []const u8,
    kind: Kind,
    /// 0 with `k` 0: the machine's default for the kind.
    n: c_int = 0,
    k: c_int = 0,
    /// The fewest rows a call has for this row to apply.
    m_min: c_int = 0,
    cfg: Config,
};

/// The config of a NAX machine with no rows here: a middle tile that every measured format ran well.
pub const fallback: Config = .{ .bm = 128, .bn = 128, .nsg = 8, .swz = 3 };

/// The rows. M5 Ultra (`applegpu_g17d`), macOS 27.2.1: the square-size winners of the format sweep (every config
/// checked against float64, GPU-timestamp medians of 11 reps): int8 236.0 TOP/s at 8192^3 (256 x 128, 16 simdgroups,
/// row-major tiles), 190.8 at 4096^3 (2D blocks of 8 x 8 tiles of 64 x 128, 8 simdgroups); bf16 128.9 TFLOP/s at 8192^3
/// (64 x 128, 4 simdgroups, groups of 8 tile rows), 121.7 at 4096^3 (2D blocks of 8 x 8 tiles of 64 x 128). The
/// per-shape rows of the slot-shape bench go above these defaults.
pub const rows = [_]Row{
    // GLM-5.3's trunk projections at 1,024 to 16,384 rows: the best checked config of each cell of GLM-5.3's
    // slot-shape bench (2026-11-29, M5 Ultra, TurboNAX b3bd5e7's kernels: nothing building beside it, 38 candidates, the warm-up of at least 20 runs and 200 ms, median of 11).
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 2048, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 2048, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 2048, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 2048, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 2048, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 16384, .k = 2048, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 16384, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 256, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 16384, .k = 2048, .m_min = 4096, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 16384, .k = 2048, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 16384, .k = 2048, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 576, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 4 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 576, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 576, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 576, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 576, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 2048, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 2048, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 2048, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 2048, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 4 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 4 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 128, .bn = 256, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 4096, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 2048, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 2048, .m_min = 4096, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 2048, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 2048, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 24576, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 24576, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 24576, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 24576, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 24576, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 12288, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 2 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 12288, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 12288, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 12288, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 12288, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 16384, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 16384, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 16384, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 16384, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 6144, .k = 16384, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 16384, .k = 2048, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 16384, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 16384, .k = 2048, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 16384, .k = 2048, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 16384, .k = 2048, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // q_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // kv_a
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 2048, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 2048, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 2048, .m_min = 8192, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 2048, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 128, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 4 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 128, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 4 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 128, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 128, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 2 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 128, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wk
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // shared gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2048, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2048, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2048, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2048, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 24576, .k = 6144, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 24576, .k = 6144, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 24576, .k = 6144, .m_min = 4096, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 24576, .k = 6144, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 24576, .k = 6144, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dense gate/up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 12288, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 12288, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 12288, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 12288, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 12288, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dense down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 16384, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 16384, .m_min = 2048, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 16384, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 16384, .m_min = 8192, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 16384, .m_min = 16384, .cfg = .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // o_proj
    // The square-size defaults (below).
    .{ .arch = "applegpu_g17d", .kind = .int8, .cfg = .{ .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .m_min = 8192, .cfg = .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 0 } },
    .{ .arch = "applegpu_g17d", .kind = .bf16, .cfg = .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = true } },
    .{ .arch = "applegpu_g17d", .kind = .bf16, .m_min = 8192, .cfg = .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3 } },
};

/// The batched GEMM's rows (src/batched/batched.zig, kind bf16; N and K the weight's), above the default below. Filled
/// from a consumer's batched slot-shape bench, as `rows` is.
pub const bmm_rows = [_]Row{
    // GLM-5.3's per-head pair over 64 heads at 1,024 to 16,384 rows (attend_wk: N 512, K 192, the weight [K, N];
    // w_v: N 256, K 512, the weight [N, K], the output [M, 64 x 256]): the best checked config of each cell of the
    // consumer's batched slot-shape bench (2026-11-30, M5 Ultra, TurboNAX d1ebff0's kernels on the served strided
    // views: nothing building beside it, 33 candidates, the warm-up of at least 20 runs and 200 ms, median of 11).
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 512, .k = 192, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // attend_wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 512, .k = 192, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // attend_wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 512, .k = 192, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // attend_wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 512, .k = 192, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // attend_wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 512, .k = 192, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // attend_wk
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 256, .k = 512, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // w_v
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 256, .k = 512, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false } }, // w_v
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 256, .k = 512, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false } }, // w_v
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 256, .k = 512, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true } }, // w_v
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 256, .k = 512, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false } }, // w_v
    .{ .arch = "applegpu_g17d", .kind = .bf16, .cfg = .{ .bm = 128, .bn = 128, .nsg = 8, .swz = 3 } },
};

/// The config a call takes (see the file comment).
pub fn pick(table: []const Row, arch: []const u8, kind: Kind, m: c_int, n: c_int, k: c_int) Config {
    if (best(table, arch, kind, m, n, k)) |c| return c;
    if (best(table, arch, kind, m, 0, 0)) |c| return c;
    return fallback;
}

fn best(table: []const Row, arch: []const u8, kind: Kind, m: c_int, n: c_int, k: c_int) ?Config {
    var out: ?Config = null;
    var at: c_int = -1;
    for (table) |r| {
        if (r.kind != kind or r.n != n or r.k != k or r.m_min > m or r.m_min <= at) continue;
        if (!std.mem.eql(u8, r.arch, arch)) continue;
        out = r.cfg;
        at = r.m_min;
    }
    return out;
}

/// The configs the slot-shape bench and the correctness suite run: the format sweep's device-tensor configs (the
/// threadgroup-staged ones never won a size there).
pub const candidates = [_]Config{
    .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 0 },
    .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3 },
    .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = true },
    .{ .bm = 64, .bn = 128, .nsg = 8, .swz = 0 },
    .{ .bm = 64, .bn = 128, .nsg = 8, .swz = 3 },
    .{ .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true },
    .{ .bm = 128, .bn = 128, .nsg = 8, .swz = 0 },
    .{ .bm = 128, .bn = 128, .nsg = 8, .swz = 3 },
    .{ .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = true },
    .{ .bm = 128, .bn = 128, .nsg = 16, .swz = 0 },
    .{ .bm = 128, .bn = 128, .nsg = 16, .swz = 3 },
    .{ .bm = 128, .bn = 128, .nsg = 16, .swz = 3, .two = true },
    .{ .bm = 128, .bn = 256, .nsg = 16, .swz = 0 },
    .{ .bm = 128, .bn = 256, .nsg = 16, .swz = 3 },
    .{ .bm = 128, .bn = 256, .nsg = 16, .swz = 3, .two = true },
    .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 0 },
    .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 3 },
    .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 3, .two = true },
    .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 2, .two = true },
    .{ .bm = 64, .bn = 128, .nsg = 8, .swz = 2, .two = true },
    .{ .mode = 1, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3 },
    .{ .mode = 1, .bm = 128, .bn = 256, .nsg = 16, .bk = 64, .swz = 3 },
    // 64-deep K steps on 64 x 128 tiles (w8a8's own structure) and on 128 x 128 and 256 x 64 tiles.
    .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0 },
    .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3 },
    .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true },
    .{ .mode = 1, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 0 },
    .{ .mode = 1, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true },
    .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0 },
    .{ .mode = 1, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3 },
    // 256 x 64 tiles with the library's K loop.
    .{ .bm = 256, .bn = 64, .nsg = 8, .swz = 0 },
    .{ .bm = 256, .bn = 64, .nsg = 8, .swz = 3 },
    .{ .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = true },
    .{ .bm = 256, .bn = 64, .nsg = 16, .swz = 3 },
    // Split-K, slice-major (for the large cells, where the 256 x 128 family collapses at 8192-16384 rows).
    .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .split = 2 },
    .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .split = 4 },
    .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 0, .split = 2 },
    .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 0, .split = 4 },
    .{ .bm = 128, .bn = 128, .nsg = 8, .swz = 3, .two = true, .split = 2 },
};

test "turbonax tune: a shape row beats the default, the largest m_min at or below the rows wins, other machines fall back" {
    const t = [_]Row{
        .{ .arch = "g", .kind = .int8, .cfg = .{ .bm = 1, .bn = 1, .nsg = 1 } },
        .{ .arch = "g", .kind = .int8, .m_min = 4096, .cfg = .{ .bm = 2, .bn = 2, .nsg = 2 } },
        .{ .arch = "g", .kind = .int8, .n = 576, .k = 6144, .cfg = .{ .bm = 3, .bn = 3, .nsg = 3 } },
        .{ .arch = "g", .kind = .int8, .n = 576, .k = 6144, .m_min = 2048, .cfg = .{ .bm = 4, .bn = 4, .nsg = 4 } },
    };
    try std.testing.expectEqual(@as(c_int, 1), pick(&t, "g", .int8, 1024, 2048, 6144).bm);
    try std.testing.expectEqual(@as(c_int, 2), pick(&t, "g", .int8, 8192, 2048, 6144).bm);
    try std.testing.expectEqual(@as(c_int, 3), pick(&t, "g", .int8, 1024, 576, 6144).bm);
    try std.testing.expectEqual(@as(c_int, 4), pick(&t, "g", .int8, 16384, 576, 6144).bm);
    try std.testing.expectEqual(fallback.bm, pick(&t, "g", .bf16, 1024, 576, 6144).bm);
    try std.testing.expectEqual(fallback.bm, pick(&t, "h", .int8, 1024, 576, 6144).bm);
    try std.testing.expectEqual(@as(usize, 38), candidates.len);
}
