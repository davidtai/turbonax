//! The tuning table: the kernel config each GEMM call takes, keyed by machine, operand kind and shape. The rows come
//! from a consumer's slot-shape bench, which prints one `TUNE` line a (kind, N, K, rows) with its best checked config;
//! a row is added here by hand from such a line, with the run it came from named in its comment.
//!
//! The machine key is the GPU architecture string MLX reports (`applegpu_g17d`, ...). `pick` takes, in order:
//!   1. the row of this machine, kind, N and K with the largest `m_min` at or below the call's rows;
//!   2. this machine's default row for the kind (N = K = 0), the same way;
//!   3. `fallback` (any NAX machine without rows).

const std = @import("std");
const builtin = @import("builtin");

/// The operand kinds of the library's GEMM.
pub const Kind = enum { int8, bf16 };

/// One kernel config (src/kernels/gemm.metal's defines; modes 2 and 3 also src/w8a8/w8a8_fold.metal's).
pub const Config = struct {
    /// 0: device tensors with the library's K loop; 1: a K loop of `bk`-deep slices; 2: a block fold (`gemmI8Block`)
    /// on gemm.metal's cooperative tile, one `fb`-deep multiply a K-block (layout C); 3: a block fold on
    /// w8a8_fold.metal's per-SIMD-group MMAs, a 64 x 128 tile of 8 SIMD groups (layout S).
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
    /// Modes 2 and 3, the format's fold (docs/int8-formats.md; set from the format by `withFormat`): 1 `B` / `B/R`
    /// (an f32 fold a K-block); 0 for modes 0 and 1.
    fold: c_int = 0,
    /// The K-block b of the fold (32, 64, 128 or 256).
    fb: c_int = 0,
    /// `B<b>F/RF`: the weights scaled per row.
    wrow: bool = false,
};

/// `cfg`'s tile with the fold of format `f` (whose rotation is the caller's), or null when `f` has no fold (`R`).
pub fn withFormat(cfg: Config, f: @import("w8a8/w8a8_block_f64.zig").Format) ?Config {
    var c = cfg;
    switch (f.scale) {
        .row => return null,
        .block => {
            c.fold = 1;
            c.wrow = f.wrow;
        },
    }
    c.fb = @intCast(f.b);
    return c;
}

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
    // Inkling 2 Mini, Vision, DFlash2, and lm_head across M = 16..8192+ (M5 Ultra NAX, padded and unpadded widths):
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 w6 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 512, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 w6 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 w6 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 w6 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 w6 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 w6 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 w6
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 512, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 w6
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 w6
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 w6
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 w6
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 w6
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 q4 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 512, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 q4 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 q4 (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 512, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 6144, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 6144, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 kv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 2 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 6144, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 k/v
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 128, .bn = 256, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 6144, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32, .k = 2304, .m_min = 16, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // inkling2 kd/vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 2 } }, // inkling2 kd/vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 kd/vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 64, .k = 2304, .m_min = 16, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // inkling2 kd/vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 64, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 2 } }, // inkling2 kd/vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 64, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 kd/vd (padded)
    // Vision shapes
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 3072, .k = 1024, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 3072, .k = 1024, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 1024, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 1024, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 1024, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 1024, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 4096, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 4096, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 4096, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 4096, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // vision
    // DFlash2 + lm_head
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 9216, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // dflash2 fc
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 9216, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 2 } }, // dflash2 fc
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 9216, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 fc
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 4 } }, // dflash2 down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 2 } }, // dflash2 down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dflash2 qkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 qkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 qkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dflash2 gate_up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 gate_up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 gate_up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dflash2 conv.proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 conv.proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 576, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 conv.proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 256, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dflash2 sel
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 256, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 sel
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 256, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 sel
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 201024, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // lm_head
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 201024, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // lm_head
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 201024, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // lm_head
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 201024, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // lm_head
    // Inkling 2 router ([M >= 512, 2304] @ [128, 2304]^T): split-K saturates wide NAX cores. Below 512 rows the table
    // keeps the bf16 default (the 512 row equals it); `router_small_m` is the small-M split-K config a caller asks for
    // by name, so the table's pick at those rows does not change for callers that did not ask.
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 2304, .m_min = 512, .cfg = .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = true } }, // router medium-M generic
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 2 } }, // router
    // Qwen4-35B-A3B hyper-connection up projection (RF, K 256).
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8192, .k = 256, .m_min = 16, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // hc_up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8192, .k = 256, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // hc_up
    // DeepSeek-V4.1-Flash's HINT8-RF trunk (CommunityServe nvfp4_ds41) at 1,024 to 16,384 rows, from a tile race on the M5
    // Ultra 512 GB (macOS 27.2.1), 2026-12-15 (UTC): 40 candidates against the w8a8 tile, at least 20 untimed runs and 200
    // ms, median of 11; its log is not in this repository. The winners run at 85-103% of the 8192³ square rate (236.0
    // TOP/s; the square defaults these shapes took: 61-99%). RF sums are exact in int32: any tile, the same bits.
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32768, .k = 1280, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32768, .k = 1280, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32768, .k = 1280, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32768, .k = 1280, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 32768, .k = 1280, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // wq_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 8192, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wo_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 8192, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wo_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 8192, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wo_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 8192, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wo_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 8192, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wo_b
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4608, .k = 5120, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // shared gate+up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4608, .k = 5120, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // shared gate+up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4608, .k = 5120, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate+up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4608, .k = 5120, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate+up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4608, .k = 5120, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared gate+up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 5120, .k = 2304, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = true, .split = 1 } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1792, .k = 5120, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wq_a+wkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1792, .k = 5120, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // wq_a+wkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1792, .k = 5120, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wq_a+wkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1792, .k = 5120, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wq_a+wkv
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1792, .k = 5120, .m_min = 16384, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // wq_a+wkv
    // The square-size defaults (below).
    .{ .arch = "applegpu_g17d", .kind = .int8, .cfg = .{ .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .m_min = 8192, .cfg = .{ .bm = 256, .bn = 128, .nsg = 16, .swz = 0 } },
    .{ .arch = "applegpu_g17d", .kind = .bf16, .cfg = .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3, .two = true } },
    .{ .arch = "applegpu_g17d", .kind = .bf16, .m_min = 8192, .cfg = .{ .bm = 64, .bn = 128, .nsg = 4, .swz = 3 } },
};

/// The Inkling 2 router's small-M config ([16 to 511, 2304] @ [128, 2304]^T, bf16 into f32): split-K 9, 36
/// threadgroups at 16 rows. Not a `rows` entry: its f32 sum order differs from the table's default at those rows, so
/// only a caller that names it (`gemmWith`) gets it.
pub const router_small_m: Config = .{ .mode = 0, .bm = 32, .bn = 32, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 9 };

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

/// The block-fold rows (`gemmI8Block`'s tile, kind int8, N and K the weight's), apart from the same-bits rows above:
/// a fold changes the output bits, so a fold tile is never a `gemmI8` row. Filled from a tile race on the M5 Ultra over
/// these shapes; its log is not in this repository.
pub const block_rows = [_]Row{
    // Inkling 2
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8640, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 8600, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6592, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    // Vision
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 3072, .k = 1024, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 3072, .k = 1024, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 1024, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 1024, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 1024, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 1024, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 4096, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 4096, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 4096, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 4096, .k = 4096, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    // DFlash2
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 9216, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 9216, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6144, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    // Qwen4-35B-A3B
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 12288, .k = 2048, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } }, // gdn qkvz
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 12288, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true } }, // gdn qkvz
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 9856, .k = 2048, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } }, // attn qkvi
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 9856, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false } }, // attn qkvi
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 4096, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } }, // gdn out / attn o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 4096, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } }, // gdn out / attn o_proj
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2048, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } }, // shared gate_up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1024, .k = 2048, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true } }, // shared gate_up
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 512, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2048, .k = 512, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true } }, // shared down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 256, .k = 8192, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 } }, // hc down
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 256, .k = 8192, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 } }, // hc down
    // Generic fallbacks
    .{ .arch = "applegpu_g17d", .kind = .int8, .cfg = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 0, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .m_min = 8192, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3 } },
};

var g_smallm_blk_max_m_env: std.atomic.Value(c_int) = .init(0);

/// Opt-in max `M` for `qwen4SmallMBlockConfig` mode 6 (`512` default; `512..1024` via
/// `TNX_SMALLM_BLK_TILE_MAX_M` or `1024` via `TNX_SMALLM_BLK_M1024=1`).
pub fn smallMBlockMode6MaxM() c_int {
    const cached = g_smallm_blk_max_m_env.load(.acquire);
    if (cached > 0) return cached;
    const val: c_int = if (builtin.link_libc) blk: {
        if (std.c.getenv("TNX_SMALLM_BLK_TILE_MAX_M")) |raw| {
            const sp = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            const parsed = std.fmt.parseInt(c_int, sp, 10) catch 512;
            break :blk @max(@as(c_int, 512), @min(@as(c_int, 1024), parsed));
        }
        if (std.c.getenv("TNX_SMALLM_BLK_M1024")) |raw| {
            const sp = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (std.mem.eql(u8, sp, "1") or std.mem.eql(u8, sp, "true")) break :blk 1024;
        }
        break :blk 512;
    } else 512;
    g_smallm_blk_max_m_env.store(val, .release);
    return val;
}

/// Explicit override for `smallMBlockMode6MaxM` (tests & benchmarks; `null` restores env-driven cache).
pub fn setSmallMBlkMaxMOverride(max_m: ?c_int) void {
    const v: c_int = if (max_m) |m_val| @max(@as(c_int, 512), @min(@as(c_int, 1024), m_val)) else 0;
    g_smallm_blk_max_m_env.store(v, .release);
}

var g_b64_dense_qkv_bm256_env: std.atomic.Value(u8) = .init(255); // 255=unset, 0=off(default), 1=BM256x64 NSG8, 2=BM256x64 NSG16(CAP32), 3=BM256x128 NSG16
var g_b64_dense_out_split2_env: std.atomic.Value(u8) = .init(255); // 255=unset, 0=off(default), 1=BM128x64 s2, 2=BM256x64 s2, 3=BM256x64 s4, 4=BM256x32 s2
var g_w28_tune_fix_env: std.atomic.Value(u8) = .init(255); // 255=unset, 0=off(default), 1=on

/// Opt-in Wave 28B dense tile cliff fixes (`TNX_W28_TUNE_FIX=0|1`, default `0` = off):
///   - Extends `b64DenseOverrideConfig` upper bound from `M <= 256` to `M <= 320` (fixes `W=5, M=320` `out_proj`/`o_proj` cliff).
///   - For `mode=6` `out_proj`/`o_proj` (`N=2048, K=4096`) at `65 <= M <= 159`: uses `BM=64, BN=32, NSG=4, split=2`
///     (256 TGs = 3.2 waves on 80 cores vs 128 TGs / 1.6 waves at `split=1`).
///   - For `mode=6` GDN `in_proj_qkvz` (`N=12288, K=2048`) at `65 <= M <= 128`: returns `null` so it falls through to
///     `block_rows` (`BM=128, BN=64, NSG=8, swz=3, split=1` -> `TM=1`, 1x weight reads instead of `BM=64` 2x reads).
pub fn w28TuneFixEnabled() bool {
    const cached = g_w28_tune_fix_env.load(.acquire);
    if (cached != 255) return cached != 0;
    const val: u8 = if (builtin.link_libc) blk: {
        if (std.c.getenv("TNX_W28_TUNE_FIX")) |raw| {
            const sp = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (std.mem.eql(u8, sp, "1") or std.mem.eql(u8, sp, "true")) break :blk 1;
        }
        break :blk 0;
    } else 0;
    g_w28_tune_fix_env.store(val, .release);
    return val != 0;
}

/// Explicit override for `w28TuneFixEnabled` (tests & benchmarks; `null` restores env-driven cache).
pub fn setW28TuneFixOverride(enabled: ?bool) void {
    const v: u8 = if (enabled) |e| (if (e) 1 else 0) else 255;
    g_w28_tune_fix_env.store(v, .release);
}

/// Opt-in B=64 `M in [160..256]` QKV (`K == 2048, N >= 8192`) block-fold tile override (`TNX_B64_DENSE_QKV_BM256`, default `0` = off):
///   - `1`: `BM=256, BN=64, NSG=8, swz=3, split=1` (`CAP=64`, 10 KB SMEM, 192/154 TGs, 2x weight reuse vs `BM=128`)
///   - `2`: `BM=256, BN=64, NSG=16, swz=3, split=1` (`CAP=32` -> enables `MODE2_PIPE` double-buffer, 10 KB SMEM, 192/154 TGs)
///   - `3`: `BM=256, BN=128, NSG=16, swz=3, split=1` (`CAP=64`, 12 KB SMEM, 96/77 TGs; `BM=256, BN=128, NSG=8` is illegal `CAP=128 > 64`)
pub fn b64DenseQkvBm256Mode() u8 {
    const cached = g_b64_dense_qkv_bm256_env.load(.acquire);
    if (cached != 255) return cached;
    const val: u8 = if (builtin.link_libc) blk: {
        if (std.c.getenv("TNX_B64_DENSE_QKV_BM256")) |raw| {
            const sp = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (sp.len == 1 and sp[0] >= '1' and sp[0] <= '3') break :blk sp[0] - '0';
        }
        break :blk 0;
    } else 0;
    g_b64_dense_qkv_bm256_env.store(val, .release);
    return val;
}

/// Explicit override for `b64DenseQkvBm256Mode` (tests & benchmarks; `null` restores env-driven cache).
pub fn setB64DenseQkvBm256Override(mode: ?u8) void {
    const v: u8 = if (mode) |mv| (if (mv <= 3) mv else 0) else 255;
    g_b64_dense_qkv_bm256_env.store(v, .release);
}

/// Opt-in B=64 `M in [160..256]` `out_proj`/`o_proj` (`N == 2048, K == 4096`) deterministic split-K override (`TNX_B64_DENSE_OUT_SPLIT2`, default `0` = off):
///   - `1`: `BM=128, BN=64, NSG=8, swz=3, split=2` (`CAP=32`, 6 KB SMEM, 128 TGs = 1.6 waves on 80c)
///   - `2`: `BM=256, BN=64, NSG=8, swz=3, split=2` (`CAP=64`, 10 KB SMEM, 64 TGs = 0.8 waves on 80c, 1x weight read)
///   - `3`: `BM=256, BN=64, NSG=8, swz=3, split=4` (`CAP=64`, 5 KB SMEM, 128 TGs = 1.6 waves on 80c, 1x weight read)
///   - `4`: `BM=256, BN=32, NSG=8, swz=3, split=2` (`CAP=32`, 9 KB SMEM, 128 TGs = 1.6 waves on 80c, 1x weight read)
pub fn b64DenseOutSplit2Mode() u8 {
    const cached = g_b64_dense_out_split2_env.load(.acquire);
    if (cached != 255) return cached;
    const val: u8 = if (builtin.link_libc) blk: {
        if (std.c.getenv("TNX_B64_DENSE_OUT_SPLIT2")) |raw| {
            const sp = std.mem.trim(u8, std.mem.sliceTo(raw, 0), " \t\r\n");
            if (sp.len == 1 and sp[0] >= '1' and sp[0] <= '4') break :blk sp[0] - '0';
        }
        break :blk 0;
    } else 0;
    g_b64_dense_out_split2_env.store(val, .release);
    return val;
}

/// Explicit override for `b64DenseOutSplit2Mode` (tests & benchmarks; `null` restores env-driven cache).
pub fn setB64DenseOutSplit2Override(mode: ?u8) void {
    const v: u8 = if (mode) |mv| (if (mv <= 4) mv else 0) else 255;
    g_b64_dense_out_split2_env.store(v, .release);
}

/// Granular env-gated (default OFF) B=64 `M in [160..256]` (or `[160..320]` with `TNX_W28_TUNE_FIX=1`)
/// block-fold (`mode=2`) tile overrides for Qwen4 dense projections.
pub fn b64DenseOverrideConfig(m: c_int, n: c_int, k: c_int) ?Config {
    const max_m: c_int = if (w28TuneFixEnabled()) 320 else 256;
    if (m < 160 or m > max_m) return null;
    if (k == 2048 and (n == 12288 or n == 9856)) {
        return switch (b64DenseQkvBm256Mode()) {
            1 => .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 1 },
            2 => .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 16, .swz = 3, .two = false, .split = 1 },
            3 => .{ .mode = 2, .bm = 256, .bn = 128, .nsg = 16, .swz = 3, .two = false, .split = 1 },
            else => null,
        };
    }
    if (n == 2048 and k == 4096) {
        return switch (b64DenseOutSplit2Mode()) {
            1 => .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 },
            2 => .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 },
            3 => .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 4 },
            4 => .{ .mode = 2, .bm = 256, .bn = 32, .nsg = 8, .swz = 3, .two = false, .split = 2 },
            else => null,
        };
    }
    return null;
}

/// Opt-in small-M (`M = 16..128` for modes 1..4; `M = 16..256` for mode 5; `M = 16..512` default or up to `1024` via
/// `TNX_SMALLM_BLK_M1024=1` / `TNX_SMALLM_BLK_TILE_MAX_M` for mode 6) block-fold NAX tile presets for
/// Qwen4-35B-A3B verify & DFlash2 shapes on M5 Ultra:
///   - `N=2048, K=4096` (30x GDN `out_proj` + 10x Attn `o_proj`): baseline `BM=128, BN=64, split=1` launches only
///     32 TGs on 80 cores; `BM=32/64` + `split=2/4` lifts occupancy to 64..128 TGs with less M-padding waste.
///   - `N=12288, K=2048` (GDN `in_proj_qkvz` & DFlash2 `gate_up`) and `N=9856, K=2048` (Attn `joined_qkvi`): `BM=64`
///     avoids 2x M-padding waste at `M <= 64` (modes 2/3) or across `M <= 128` (mode 4).
///   - MoE shared expert & DFlash2 `BITS=80` shapes (modes 3/4):
///     - `(1024, 2048)` (`shared_gate_up`): `BM=64, BN=64, NSG=4`, `split=4` (`M <= 64`, 64 TGs) / `split=2` (`65..128`, 64 TGs).
///     - `(2048, 512)` (`shared_down`): `BM=64, BN=64, NSG=4, split=2` (`M <= 64`, 64 TGs).
///     - `(2560, 2048)` (DFlash2 `qkv_proj`): `BM=64, BN=64, NSG=4, split=2` (`M <= 64`, 80 TGs; `65..128`, 160 TGs).
///     - `(2048, 2048)` (DFlash2 `o_proj`): `BM=64, BN=64, NSG=4, split=2` (`M <= 64`, 64 TGs; `65..128`, 128 TGs).
///     - `(2048, 6144)` (DFlash2 `mlp_down`): `BM=64, BN=64, NSG=4`, `split=4` (`M <= 64`, 128 TGs) / `split=2` (`65..128`, 128 TGs).
///     - `(12288, 2048)` (DFlash2 `gate_up` at `65..128`): `BM=64, BN=64, NSG=4, split=1` (384 TGs in modes 3/4).
///   - Law-3 `BN=32` presets (modes 5/6, `M = 16..256`; mode 6 extends `M = 257..512` with `BM=64, BN=64, NSG=4, split=1`
///     on `(2048, 4096)`, `(2048, 512)`, `(1024, 2048)` for 96..256 TGs at half the weight reads of `BN=32`):
///     double N-tiles on 2048/1024-wide shapes to hit >=128 TGs with `split=1` (zero reduce) or 2x smaller partials,
///     and lift `(9856, 2048)` at `M <= 64` from 77 to 154 TGs.
///   - Mode `7` extends mode `6` across `M = 129..256`:
///     - `(2048, 4096)`, `(2048, 512)`, `(1024, 2048)` switch to `BM=64, BN=64, NSG=4, swz=3, split=1` (matching
///       `M = 257..512`, halving activation reads and doubling `CAP=32`).
///     - `(12288, 2048)` and `(9856, 2048)` use `BM=64, BN=128, NSG=8, swz=3, two=true, split=1` (0% M-padding waste at `M=192`).
/// Mode `0` returns `null` so default `block_rows` selection is untouched until A/B-verified.
pub fn qwen4SmallMBlockConfig(mode: u8, f: @import("w8a8/w8a8_block_f64.zig").Format, m: c_int, n: c_int, k: c_int) ?Config {
    if (mode < 1 or mode > 7) return null;
    const mode6_max_m: c_int = if (mode >= 6) smallMBlockMode6MaxM() else 512;
    if (m < 16 or (mode <= 4 and m > 128) or (mode <= 5 and m > 256) or m > mode6_max_m) return null;
    if (f.scale != .block or f.b != 256 or f.wrow) return null;
    if (mode >= 5) {
        if (b64DenseOverrideConfig(m, n, k)) |ovr| return withFormat(ovr, f);
    }
    const base: ?Config = if (n == 2048 and k == 4096) switch (mode) {
        1, 2 => .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 },
        3 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 64, .nsg = 4, .swz = 0, .two = false, .split = 4 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 },
        4 => if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else
            .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false, .split = 2 },
        5 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        6 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 64, .nsg = 4, .swz = 0, .two = false, .split = 4 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 159 and w28TuneFixEnabled())
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 256)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        7 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 64, .nsg = 4, .swz = 0, .two = false, .split = 4 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 128)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        else => null,
    } else if ((n == 12288 or n == 9856) and k == 2048) switch (mode) {
        2 => if (m <= 64) .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 } else null,
        3 => if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false, .split = 1 }
        else if (n == 12288)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            null,
        4 => .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        5, 6 => if (n == 9856)
            (if (m <= 128) .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 } else null)
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false, .split = 1 }
        else if (m <= 128)
            (if (mode == 6 and w28TuneFixEnabled())
                null
            else
                .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 })
        else
            null,
        7 => if (m <= 128)
            (if (n == 9856)
                .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 }
            else if (m <= 64)
                .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = false, .split = 1 }
            else
                .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 })
        else if (m <= 256)
            .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true, .split = 1 }
        else
            null,
        else => null,
    } else if (n == 1024 and k == 2048) switch (mode) {
        3, 4 => if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 },
        5 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 128)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        6 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 128)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 256)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        7 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 128)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        else => null,
    } else if (n == 2048 and k == 512) switch (mode) {
        3, 4 => if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else
            null,
        5 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        6 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 256)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        7 => if (m <= 32)
            .{ .mode = 2, .bm = 32, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else if (m <= 128)
            .{ .mode = 2, .bm = 64, .bn = 32, .nsg = 4, .swz = 3, .two = false, .split = 1 }
        else
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 1 },
        else => null,
    } else if ((n == 2048 or n == 2560) and k == 2048) switch (mode) {
        3, 4, 5, 6, 7 => if (m <= 128) .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 } else null,
        else => null,
    } else if (n == 2048 and k == 6144) switch (mode) {
        3, 4, 5, 6, 7 => if (m <= 64)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 4 }
        else if (m <= 128)
            .{ .mode = 2, .bm = 64, .bn = 64, .nsg = 4, .swz = 3, .two = false, .split = 2 }
        else
            null,
        else => null,
    } else null;
    return withFormat(base orelse return null, f);
}

/// The fold tile of a NAX machine with no block rows: 32 accumulators a thread, room for the f32 sums beside them.
pub const block_fallback: Config = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3 };

/// The fold tiles the race and the suite run (`withFormat` adds the fold). Layout C (mode 2) on the cooperative tile
/// shapes at 32 or 64 accumulators a thread (including 128 x 64 at 8 simdgroups = 32 accumulators a thread), plus
/// split-K; layout S (mode 3). The fold-free arm of each is mode 1 with bk = fb on the same tile (the same MMA stream,
/// one int32 sum: `gemmWith`).
pub const block_candidates = [_]Config{
    .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 4, .swz = 3 }, // 64 a thread
    .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3 }, // 32
    .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .two = true }, // 32
    .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 4, .swz = 3 }, // 64
    .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3 }, // 32
    .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true }, // 32
    .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 8, .swz = 3 }, // 64
    .{ .mode = 2, .bm = 128, .bn = 128, .nsg = 16, .swz = 3 }, // 32
    .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3 }, // 64
    .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 16, .swz = 3 }, // 32
    .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 3, .split = 2 }, // 32
    .{ .mode = 3, .bm = 64, .bn = 128, .nsg = 8, .swz = 0 },
};

/// One per-shape block-fold tile from `TNX_GEMM_W17H_OVR` (root.blockConfigFor): the mode-2 tile an N x K call takes.
/// The fold adds the K-blocks in order whatever the tile, so a tile changes the speed, not the bits.
pub const ShapeOverride = struct { n: c_int, k: c_int, cfg: Config };

pub const ShapeOverrides = struct {
    pub const max = 16;
    entries: [max]ShapeOverride = undefined,
    len: usize = 0,

    pub fn get(self: *const ShapeOverrides, n: c_int, k: c_int) ?Config {
        for (self.entries[0..self.len]) |e| {
            if (e.n == n and e.k == k) return e.cfg;
        }
        return null;
    }
};

/// Parses `raw`, entries `N,K,BM,BN,NSG,SWZ,TWO` separated by `;` (TWO is 0, 1, false or true; blank entries are skipped),
/// into `out`. Returns null when every entry is taken, else why the spec is refused (the caller names it): a malformed
/// entry, a tile the block fold has no kernel for, two entries for one shape, or more than `ShapeOverrides.max` entries.
pub fn parseShapeOverrides(raw: []const u8, out: *ShapeOverrides) ?[]const u8 {
    out.len = 0;
    var it = std.mem.splitScalar(u8, raw, ';');
    while (it.next()) |seg_raw| {
        const seg = std.mem.trim(u8, seg_raw, " \t");
        if (seg.len == 0) continue;
        var fields = std.mem.splitScalar(u8, seg, ',');
        var nums: [6]c_int = undefined;
        for (&nums) |*dst| {
            const tok = std.mem.trim(u8, fields.next() orelse return "an entry has fewer than 7 fields (N,K,BM,BN,NSG,SWZ,TWO)", " \t");
            dst.* = std.fmt.parseInt(c_int, tok, 10) catch return "a field of N,K,BM,BN,NSG,SWZ is not an integer";
        }
        const two_str = std.mem.trim(u8, fields.next() orelse return "an entry has fewer than 7 fields (N,K,BM,BN,NSG,SWZ,TWO)", " \t");
        if (fields.next() != null) return "an entry has more than 7 fields (N,K,BM,BN,NSG,SWZ,TWO)";
        const two = if (std.mem.eql(u8, two_str, "1") or std.mem.eql(u8, two_str, "true"))
            true
        else if (std.mem.eql(u8, two_str, "0") or std.mem.eql(u8, two_str, "false"))
            false
        else
            return "TWO is not 0, 1, false or true";
        const n, const k, const bm, const bn, const nsg, const swz = nums;
        if (n <= 0 or k <= 0) return "N and K must be positive";
        if (bm != 32 and bm != 64 and bm != 128 and bm != 256) return "BM is not 32, 64, 128 or 256";
        if (bn != 32 and bn != 64 and bn != 128 and bn != 256) return "BN is not 32, 64, 128 or 256";
        if (nsg < 1 or nsg > 32) return "NSG is not 1..32";
        if (@rem(bm * bn, nsg * 32) != 0 or @divTrunc(bm * bn, nsg * 32) > 64) return "BM x BN is not a multiple of NSG x 32 with at most 64 accumulators a thread";
        if (swz < 0 or swz > 8) return "SWZ is not 0..8";
        if (out.get(n, k) != null) return "two entries name the same N,K";
        if (out.len == ShapeOverrides.max) return "more than 16 entries";
        out.entries[out.len] = .{ .n = n, .k = k, .cfg = .{ .mode = 2, .bm = bm, .bn = bn, .nsg = nsg, .swz = swz, .two = two } };
        out.len += 1;
    }
    return null;
}

/// The rows' key for a GPU. Every M5 takes the rows measured on the M5 Ultra (`g17d`). They are not measured on the
/// M5, M5 Pro or M5 Max (`g17g`, `g17c`, `g17s`).
pub fn machineKey(arch: []const u8) []const u8 {
    return if (std.mem.startsWith(u8, arch, "applegpu_g17")) "applegpu_g17d" else arch;
}

test "every M5 takes the M5 Ultra's rows" {
    for ([_][]const u8{ "applegpu_g17g", "applegpu_g17c", "applegpu_g17s", "applegpu_g17d" }) |a| try std.testing.expectEqualStrings("applegpu_g17d", machineKey(a));
    for ([_][]const u8{ "applegpu_g16s", "paravirtual", "" }) |a| try std.testing.expectEqualStrings(a, machineKey(a));
}

/// The config a call takes (see the file comment).
pub fn pick(table: []const Row, arch: []const u8, kind: Kind, m: c_int, n: c_int, k: c_int) Config {
    if (kind == .int8 and table.len == block_rows.len and table.ptr == @as([]const Row, &block_rows).ptr and std.mem.eql(u8, arch, "applegpu_g17d")) {
        if (b64DenseOverrideConfig(m, n, k)) |ovr| return ovr;
    }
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
    .{ .bm = 128, .bn = 64, .nsg = 8, .swz = 3 },
    .{ .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = true },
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
    try std.testing.expectEqual(@as(usize, 40), candidates.len);
    for (candidates) |c| try std.testing.expectEqual(@as(c_int, 0), c.fold);
}

test "turbonax tune: a fold tile takes its format's fold (HINT8 B256F, B and B/R), a row-scaled format none; every block candidate keeps 64 accumulators a thread or fewer" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const t = block_fallback;
    const h8 = withFormat(t, F.hint8(2304).?).?;
    try std.testing.expect(h8.fold == 1 and h8.fb == 256 and !h8.wrow);
    const br = withFormat(t, F{ .h = 256, .scale = .block, .b = 256, .wrow = true }).?;
    try std.testing.expect(br.fold == 1 and br.fb == 256 and br.wrow);
    try std.testing.expect(withFormat(t, F.hint8(256).?) == null);
    try std.testing.expect(withFormat(t, F{ .h = 256, .scale = .row }) == null);
    for (block_candidates) |c| {
        const cap = @divExact(c.bm * c.bn, 32 * c.nsg);
        try std.testing.expect(cap <= 64);
        try std.testing.expect(c.mode == 2 or c.mode == 3);
    }
}

test "turbonax tune: every row in rows and block_rows keeps K/split alignment and its fold, and is the config picked at its own shape and m_min (no row shadows another)" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    for (rows) |row_entry| {
        const rc = row_entry.cfg;
        try std.testing.expect(rc.mode == 0 or rc.mode == 1);
        try std.testing.expect(rc.fold == 0);
        try std.testing.expect(rc.bm >= 16 and rc.bn >= 16 and rc.nsg >= 1 and rc.swz >= 0 and rc.swz <= 8 and rc.bk >= 16 and rc.split >= 1 and rc.split <= 16);
        if (row_entry.k > 0) {
            try std.testing.expect(@rem(row_entry.k, rc.split) == 0);
            const k_slice = @divExact(row_entry.k, rc.split);
            try std.testing.expect(@rem(k_slice, 64) == 0);
            if (rc.mode == 1) {
                try std.testing.expect(@rem(k_slice, rc.bk) == 0);
            }
        }
    }
    for (block_rows) |blk_entry| {
        try std.testing.expect(blk_entry.cfg.mode == 2 or blk_entry.cfg.mode == 3);
        const cap = @divExact(blk_entry.cfg.bm * blk_entry.cfg.bn, 32 * blk_entry.cfg.nsg);
        try std.testing.expect(cap <= 64);
        const fmt = if (blk_entry.k > 0) F.hint8(@intCast(blk_entry.k)).? else F{ .h = 256, .scale = .block, .b = 256 };
        const wf = withFormat(blk_entry.cfg, fmt) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(c_int, 1), wf.fold);
        try std.testing.expectEqual(@as(c_int, @intCast(fmt.b)), wf.fb);
        if (blk_entry.k > 0) {
            try std.testing.expect(@rem(blk_entry.k, blk_entry.cfg.split) == 0);
            const blk_slice = @divExact(blk_entry.k, blk_entry.cfg.split);
            try std.testing.expect(@rem(blk_slice, 64) == 0);
            try std.testing.expect(@rem(blk_slice, wf.fb) == 0);
        }
    }

    for ([_][]const Row{ &rows, &block_rows }) |table| {
        for (table) |r| try std.testing.expectEqualDeep(r.cfg, pick(table, r.arch, r.kind, r.m_min, r.n, r.k));
    }
    // Inkling 2 bf16 router (n = 128, k = 2304): the table keeps the bf16 default below 512 rows; the small-M split-K
    // config is named (`router_small_m`), not picked.
    const rt64 = pick(&rows, "applegpu_g17d", .bf16, 64, 128, 2304);
    try std.testing.expectEqualDeep(pick(&rows, "applegpu_g17d", .bf16, 64, 0, 0), rt64);
    try std.testing.expect(router_small_m.split == 9 and router_small_m.bm == 32 and router_small_m.bn == 32);
    try std.testing.expect(@rem(@as(c_int, 2304), router_small_m.split * router_small_m.bk) == 0);
    const rt512 = pick(&rows, "applegpu_g17d", .bf16, 512, 128, 2304);
    try std.testing.expect(rt512.split == 1 and rt512.bm == 64 and rt512.bn == 128);
}

test "turbonax tune: TNX_GEMM_W17H_OVR takes the served spec and refuses a malformed one by its reason" {
    var o: ShapeOverrides = .{};
    try std.testing.expectEqual(@as(?[]const u8, null), parseShapeOverrides("12288,2048,64,128,8,4,1;9856,2048,64,128,8,3,1; ;2048,512,64,128,8,3,0;10240,1024,64,256,16,3,1;2048,4096,128,256,16,3,1", &o));
    try std.testing.expectEqual(@as(usize, 5), o.len);
    const c = o.get(12288, 2048).?;
    try std.testing.expectEqual(Config{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 4, .two = true }, c);
    try std.testing.expect(!o.get(2048, 512).?.two);
    try std.testing.expectEqual(Config{ .mode = 2, .bm = 64, .bn = 256, .nsg = 16, .swz = 3, .two = true }, o.get(10240, 1024).?);
    try std.testing.expectEqual(Config{ .mode = 2, .bm = 128, .bn = 256, .nsg = 16, .swz = 3, .two = true }, o.get(2048, 4096).?);
    try std.testing.expectEqual(@as(?Config, null), o.get(2048, 5120));
    for ([_][]const u8{
        "12288,2048,64,128,8,4", // 6 fields
        "12288,2048,64,128,8,4,1,0", // 8 fields
        "12288,2048,64,x,8,4,1",
        "12288,2048,64,128,8,4,yes",
        "12288,2048,48,128,8,4,1", // BM
        "12288,2048,64,192,8,4,1", // BN
        "12288,2048,128,256,8,4,1", // 32768 elements > 64 accumulators a thread
        "12288,2048,32,32,3,4,1", // 1024 elements over 96 threads
        "12288,2048,64,128,8,9,1", // SWZ
        "0,2048,64,128,8,4,1",
        "12288,2048,64,128,8,4,1;12288,2048,128,64,8,4,1", // the same shape twice
    }) |bad| try std.testing.expect(parseShapeOverrides(bad, &o) != null);
    var many: [17 * 24]u8 = undefined;
    var w: usize = 0;
    for (0..17) |i| w += (std.fmt.bufPrint(many[w..], "{d},2048,64,128,8,3,1;", .{i + 1}) catch unreachable).len;
    try std.testing.expect(parseShapeOverrides(many[0..w], &o) != null);
}

test "turbonax tune: qwen4SmallMBlockConfig returns valid mode-2 B256F tiles and stays off at mode 0" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const fmt = F{ .h = 256, .scale = .block, .b = 256 };
    const shapes = [_][2]c_int{
        .{ 2048, 4096 },
        .{ 12288, 2048 },
        .{ 9856, 2048 },
        .{ 1024, 2048 },
        .{ 2048, 512 },
        .{ 2560, 2048 },
        .{ 2048, 2048 },
        .{ 2048, 6144 },
    };
    const ms = [_]c_int{ 15, 16, 32, 48, 64, 80, 128, 129 };
    for (shapes) |sh| {
        const n_dim = sh[0];
        const k_dim = sh[1];
        for (ms) |m_val| {
            try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(0, fmt, m_val, n_dim, k_dim));
            for ([_]u8{ 1, 2, 3, 4 }) |mode_v| {
                const got = qwen4SmallMBlockConfig(mode_v, fmt, m_val, n_dim, k_dim);
                if (m_val < 16 or m_val > 128) {
                    try std.testing.expectEqual(@as(?Config, null), got);
                    continue;
                }
                if (got) |cfg| {
                    try std.testing.expectEqual(@as(c_int, 2), cfg.mode);
                    try std.testing.expectEqual(@as(c_int, 1), cfg.fold);
                    try std.testing.expectEqual(@as(c_int, 256), cfg.fb);
                    try std.testing.expect(!cfg.wrow);
                    const cap = @divExact(cfg.bm * cfg.bn, 32 * cfg.nsg);
                    try std.testing.expect(cap <= 32);
                    try std.testing.expect(@rem(k_dim, cfg.split) == 0);
                    try std.testing.expect(@rem(@divExact(k_dim, cfg.split), cfg.fb) == 0);
                }
            }
        }
    }
    // Verify mode 1 and mode 3 concrete picks for (2048, 4096) at M=32, 64, 80
    const m1_64 = qwen4SmallMBlockConfig(1, fmt, 64, 2048, 4096).?;
    try std.testing.expect(m1_64.bm == 64 and m1_64.bn == 64 and m1_64.nsg == 4 and m1_64.split == 2);
    const m3_32 = qwen4SmallMBlockConfig(3, fmt, 32, 2048, 4096).?;
    try std.testing.expect(m3_32.bm == 32 and m3_32.bn == 64 and m3_32.nsg == 4 and m3_32.split == 4);
    const m3_80 = qwen4SmallMBlockConfig(3, fmt, 80, 2048, 4096).?;
    try std.testing.expect(m3_80.bm == 64 and m3_80.bn == 64 and m3_80.nsg == 4 and m3_80.split == 2);
    const m4_80 = qwen4SmallMBlockConfig(4, fmt, 80, 2048, 4096).?;
    try std.testing.expect(m4_80.bm == 128 and m4_80.bn == 64 and m4_80.nsg == 8 and m4_80.split == 2);
    // Verify MoE shared expert & DFlash2 shapes stay off in modes 1/2 and activate in modes 3/4
    for ([_]u8{ 1, 2 }) |m_off| {
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(m_off, fmt, 64, 1024, 2048));
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(m_off, fmt, 64, 2048, 512));
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(m_off, fmt, 64, 2560, 2048));
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(m_off, fmt, 64, 2048, 2048));
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(m_off, fmt, 64, 2048, 6144));
    }
    for ([_]u8{ 3, 4 }) |m_on| {
        const sg_64 = qwen4SmallMBlockConfig(m_on, fmt, 64, 1024, 2048).?;
        try std.testing.expect(sg_64.bm == 64 and sg_64.bn == 64 and sg_64.nsg == 4 and sg_64.swz == 3 and sg_64.split == 4);
        const sg_80 = qwen4SmallMBlockConfig(m_on, fmt, 80, 1024, 2048).?;
        try std.testing.expect(sg_80.bm == 64 and sg_80.bn == 64 and sg_80.nsg == 4 and sg_80.swz == 3 and sg_80.split == 2);
        const sd_64 = qwen4SmallMBlockConfig(m_on, fmt, 64, 2048, 512).?;
        try std.testing.expect(sd_64.bm == 64 and sd_64.bn == 64 and sd_64.nsg == 4 and sd_64.swz == 3 and sd_64.split == 2);
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(m_on, fmt, 80, 2048, 512));
        const dq_64 = qwen4SmallMBlockConfig(m_on, fmt, 64, 2560, 2048).?;
        try std.testing.expect(dq_64.bm == 64 and dq_64.bn == 64 and dq_64.nsg == 4 and dq_64.swz == 3 and dq_64.split == 2);
        const dq_128 = qwen4SmallMBlockConfig(m_on, fmt, 128, 2560, 2048).?;
        try std.testing.expect(dq_128.bm == 64 and dq_128.bn == 64 and dq_128.nsg == 4 and dq_128.swz == 3 and dq_128.split == 2);
        const do_64 = qwen4SmallMBlockConfig(m_on, fmt, 64, 2048, 2048).?;
        try std.testing.expect(do_64.bm == 64 and do_64.bn == 64 and do_64.nsg == 4 and do_64.swz == 3 and do_64.split == 2);
        const do_128 = qwen4SmallMBlockConfig(m_on, fmt, 128, 2048, 2048).?;
        try std.testing.expect(do_128.bm == 64 and do_128.bn == 64 and do_128.nsg == 4 and do_128.swz == 3 and do_128.split == 2);
        const dm_64 = qwen4SmallMBlockConfig(m_on, fmt, 64, 2048, 6144).?;
        try std.testing.expect(dm_64.bm == 64 and dm_64.bn == 64 and dm_64.nsg == 4 and dm_64.swz == 3 and dm_64.split == 4);
        const dm_128 = qwen4SmallMBlockConfig(m_on, fmt, 128, 2048, 6144).?;
        try std.testing.expect(dm_128.bm == 64 and dm_128.bn == 64 and dm_128.nsg == 4 and dm_128.swz == 3 and dm_128.split == 2);
        const dgu_128 = qwen4SmallMBlockConfig(m_on, fmt, 128, 12288, 2048).?;
        try std.testing.expect(dgu_128.bm == 64 and dgu_128.bn == 64 and dgu_128.nsg == 4 and dgu_128.swz == 3 and dgu_128.split == 1);
    }
}

test "turbonax tune: qwen4SmallMBlockConfig modes 5 (M=16..256) and 6 (M=16..512) tiles" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const fmt = F{ .h = 256, .scale = .block, .b = 256 };
    defer setB64DenseQkvBm256Override(null);
    defer setB64DenseOutSplit2Override(null);
    defer setW28TuneFixOverride(null);
    setB64DenseQkvBm256Override(0);
    setB64DenseOutSplit2Override(0);
    setW28TuneFixOverride(false);
    const shapes = [_][2]c_int{
        .{ 2048, 512 },
        .{ 1024, 2048 },
        .{ 2048, 4096 },
        .{ 9856, 2048 },
        .{ 12288, 2048 },
        .{ 2560, 2048 },
        .{ 2048, 2048 },
        .{ 2048, 6144 },
    };
    const ms = [_]c_int{ 15, 16, 32, 33, 64, 65, 128, 129, 256, 257, 384, 512, 513 };
    for (shapes) |sh| {
        const n_dim = sh[0];
        const k_dim = sh[1];
        for (ms) |m_val| {
            try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(8, fmt, m_val, n_dim, k_dim));
            for ([_]u8{ 5, 6 }) |mode_v| {
                const got = qwen4SmallMBlockConfig(mode_v, fmt, m_val, n_dim, k_dim);
                const max_m_mode: c_int = if (mode_v == 6) 512 else 256;
                if (m_val < 16 or m_val > max_m_mode) {
                    try std.testing.expectEqual(@as(?Config, null), got);
                    continue;
                }
                if (got) |cfg| {
                    try std.testing.expectEqual(@as(c_int, 2), cfg.mode);
                    try std.testing.expectEqual(@as(c_int, 1), cfg.fold);
                    try std.testing.expectEqual(@as(c_int, 256), cfg.fb);
                    try std.testing.expect(!cfg.wrow);
                    const cap = @divExact(cfg.bm * cfg.bn, 32 * cfg.nsg);
                    try std.testing.expect(cap >= 8 and cap <= 32);
                    try std.testing.expect(@rem(k_dim, cfg.split) == 0);
                    try std.testing.expect(@rem(@divExact(k_dim, cfg.split), cfg.fb) == 0);
                }
            }
        }
    }

    // (2048, 512) shared_down
    const sd5_32 = qwen4SmallMBlockConfig(5, fmt, 32, 2048, 512).?;
    try std.testing.expect(sd5_32.bm == 32 and sd5_32.bn == 32 and sd5_32.nsg == 4 and sd5_32.split == 2);
    const sd5_64 = qwen4SmallMBlockConfig(5, fmt, 64, 2048, 512).?;
    try std.testing.expect(sd5_64.bm == 32 and sd5_64.bn == 32 and sd5_64.nsg == 4 and sd5_64.split == 1);
    const sd6_64 = qwen4SmallMBlockConfig(6, fmt, 64, 2048, 512).?;
    try std.testing.expect(sd6_64.bm == 64 and sd6_64.bn == 32 and sd6_64.nsg == 4 and sd6_64.split == 2);
    for ([_]u8{ 5, 6 }) |mv| {
        for ([_]c_int{ 65, 128, 129, 256 }) |m_hi| {
            const sd_hi = qwen4SmallMBlockConfig(mv, fmt, m_hi, 2048, 512).?;
            try std.testing.expect(sd_hi.bm == 64 and sd_hi.bn == 32 and sd_hi.nsg == 4 and sd_hi.split == 1);
        }
    }
    for ([_]c_int{ 257, 384, 512 }) |m_512| {
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(5, fmt, m_512, 2048, 512));
        const sd6_512 = qwen4SmallMBlockConfig(6, fmt, m_512, 2048, 512).?;
        try std.testing.expect(sd6_512.bm == 64 and sd6_512.bn == 64 and sd6_512.nsg == 4 and sd6_512.swz == 3 and sd6_512.split == 1);
    }

    // (1024, 2048) shared_gate_up
    const sg5_64 = qwen4SmallMBlockConfig(5, fmt, 64, 1024, 2048).?;
    try std.testing.expect(sg5_64.bm == 32 and sg5_64.bn == 32 and sg5_64.nsg == 4 and sg5_64.split == 2);
    const sg6_64 = qwen4SmallMBlockConfig(6, fmt, 64, 1024, 2048).?;
    try std.testing.expect(sg6_64.bm == 64 and sg6_64.bn == 32 and sg6_64.nsg == 4 and sg6_64.split == 4);
    const sg5_128 = qwen4SmallMBlockConfig(5, fmt, 128, 1024, 2048).?;
    try std.testing.expect(sg5_128.bm == 32 and sg5_128.bn == 32 and sg5_128.nsg == 4 and sg5_128.split == 1);
    const sg6_128 = qwen4SmallMBlockConfig(6, fmt, 128, 1024, 2048).?;
    try std.testing.expect(sg6_128.bm == 64 and sg6_128.bn == 32 and sg6_128.nsg == 4 and sg6_128.split == 2);
    for ([_]u8{ 5, 6 }) |mv| {
        const sg_256 = qwen4SmallMBlockConfig(mv, fmt, 256, 1024, 2048).?;
        try std.testing.expect(sg_256.bm == 64 and sg_256.bn == 32 and sg_256.nsg == 4 and sg_256.split == 1);
    }
    for ([_]c_int{ 257, 384, 512 }) |m_512| {
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(5, fmt, m_512, 1024, 2048));
        const sg6_512 = qwen4SmallMBlockConfig(6, fmt, m_512, 1024, 2048).?;
        try std.testing.expect(sg6_512.bm == 64 and sg6_512.bn == 64 and sg6_512.nsg == 4 and sg6_512.swz == 3 and sg6_512.split == 1);
    }

    // (2048, 4096) GDN out_proj / QSA o_proj
    const op5_64 = qwen4SmallMBlockConfig(5, fmt, 64, 2048, 4096).?;
    try std.testing.expect(op5_64.bm == 64 and op5_64.bn == 32 and op5_64.nsg == 4 and op5_64.split == 2);
    const op6_64 = qwen4SmallMBlockConfig(6, fmt, 64, 2048, 4096).?;
    try std.testing.expect(op6_64.bm == 64 and op6_64.bn == 64 and op6_64.nsg == 4 and op6_64.split == 4);
    for ([_]u8{ 5, 6 }) |mv| {
        for ([_]c_int{ 65, 128, 129, 256 }) |m_hi| {
            const op_hi = qwen4SmallMBlockConfig(mv, fmt, m_hi, 2048, 4096).?;
            try std.testing.expect(op_hi.bm == 64 and op_hi.bn == 32 and op_hi.nsg == 4 and op_hi.split == 1);
        }
    }
    for ([_]c_int{ 257, 384, 512 }) |m_512| {
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(5, fmt, m_512, 2048, 4096));
        const op6_512 = qwen4SmallMBlockConfig(6, fmt, m_512, 2048, 4096).?;
        try std.testing.expect(op6_512.bm == 64 and op6_512.bn == 64 and op6_512.nsg == 4 and op6_512.swz == 3 and op6_512.split == 1);
    }

    // (9856, 2048) QSA joined_qkvi & (12288, 2048) GDN in_proj_qkvz stay null above M=128
    for ([_]u8{ 5, 6 }) |mv| {
        for ([_]c_int{ 33, 64, 65, 128 }) |m_qk| {
            const qk = qwen4SmallMBlockConfig(mv, fmt, m_qk, 9856, 2048).?;
            try std.testing.expect(qk.bm == 64 and qk.bn == 64 and qk.nsg == 4 and qk.split == 1);
        }
        for ([_]c_int{ 129, 384, 512 }) |m_off| {
            try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(mv, fmt, m_off, 9856, 2048));
            try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(mv, fmt, m_off, 12288, 2048));
        }
    }
}

test "turbonax tune: qwen4SmallMBlockConfig mode 6 opt-in M=513..1024 extension" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const fmt = F{ .h = 256, .scale = .block, .b = 256 };
    defer setSmallMBlkMaxMOverride(null);

    // Default (512): M=513..1024 returns null (explicitly pin 512 so exported env vars cannot flake this check).
    setSmallMBlkMaxMOverride(512);
    try std.testing.expectEqual(@as(c_int, 512), smallMBlockMode6MaxM());
    try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, 513, 2048, 4096));
    try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, 1024, 1024, 2048));

    // Opt-in 1024: (2048, 4096), (1024, 2048), (2048, 512) get BM=64, BN=64, NSG=4, swz=3, split=1 at M=513..1024.
    setSmallMBlkMaxMOverride(1024);
    try std.testing.expectEqual(@as(c_int, 1024), smallMBlockMode6MaxM());
    for ([_][2]c_int{ .{ 2048, 4096 }, .{ 1024, 2048 }, .{ 2048, 512 } }) |sh| {
        for ([_]c_int{ 513, 768, 1024 }) |m_ext| {
            const cfg = qwen4SmallMBlockConfig(6, fmt, m_ext, sh[0], sh[1]).?;
            try std.testing.expect(cfg.mode == 2 and cfg.bm == 64 and cfg.bn == 64 and cfg.nsg == 4 and cfg.swz == 3 and cfg.split == 1);
            try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(5, fmt, m_ext, sh[0], sh[1]));
        }
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, 1025, sh[0], sh[1]));
    }
    // Wide projections remain null above M=128 even with 1024 extension enabled.
    try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, 768, 9856, 2048));
    try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, 768, 12288, 2048));
    // Clamp bounds check.
    setSmallMBlkMaxMOverride(2048);
    try std.testing.expectEqual(@as(c_int, 1024), smallMBlockMode6MaxM());
    setSmallMBlkMaxMOverride(128);
    try std.testing.expectEqual(@as(c_int, 512), smallMBlockMode6MaxM());
}

test "turbonax tune: qwen4SmallMBlockConfig mode 7 M=129..256 dense tile fix" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const fmt = F{ .h = 256, .scale = .block, .b = 256 };
    defer setSmallMBlkMaxMOverride(null);
    defer setB64DenseQkvBm256Override(null);
    defer setB64DenseOutSplit2Override(null);
    defer setW28TuneFixOverride(null);
    setSmallMBlkMaxMOverride(512);
    setB64DenseQkvBm256Override(0);
    setB64DenseOutSplit2Override(0);
    setW28TuneFixOverride(false);

    const shapes = [_][2]c_int{
        .{ 2048, 4096 },
        .{ 2048, 512 },
        .{ 1024, 2048 },
        .{ 12288, 2048 },
        .{ 9856, 2048 },
        .{ 2560, 2048 },
        .{ 2048, 2048 },
        .{ 2048, 6144 },
    };
    const ms = [_]c_int{ 15, 16, 32, 64, 128, 129, 192, 256, 257, 384, 512, 513 };
    for (shapes) |sh| {
        const n_dim = sh[0];
        const k_dim = sh[1];
        for (ms) |m_val| {
            const got = qwen4SmallMBlockConfig(7, fmt, m_val, n_dim, k_dim);
            if (m_val < 16 or m_val > 512) {
                try std.testing.expectEqual(@as(?Config, null), got);
                continue;
            }
            if (got) |cfg| {
                try std.testing.expectEqual(@as(c_int, 2), cfg.mode);
                try std.testing.expectEqual(@as(c_int, 1), cfg.fold);
                try std.testing.expectEqual(@as(c_int, 256), cfg.fb);
                try std.testing.expect(!cfg.wrow);
                const cap = @divExact(cfg.bm * cfg.bn, 32 * cfg.nsg);
                try std.testing.expect(cap >= 8 and cap <= 32);
                try std.testing.expect(@rem(k_dim, cfg.split) == 0);
                try std.testing.expect(@rem(@divExact(k_dim, cfg.split), cfg.fb) == 0);
            }
            if (m_val <= 128 or m_val >= 257) {
                try std.testing.expectEqualDeep(qwen4SmallMBlockConfig(6, fmt, m_val, n_dim, k_dim), got);
            }
        }
    }

    // M in [129, 256]: (2048, 4096), (2048, 512), (1024, 2048) -> BM=64, BN=64, NSG=4, swz=3, split=1.
    for ([_][2]c_int{ .{ 2048, 4096 }, .{ 2048, 512 }, .{ 1024, 2048 } }) |sh| {
        for ([_]c_int{ 129, 192, 256 }) |m_mid| {
            const c7 = qwen4SmallMBlockConfig(7, fmt, m_mid, sh[0], sh[1]).?;
            try std.testing.expect(c7.bm == 64 and c7.bn == 64 and c7.nsg == 4 and c7.swz == 3 and !c7.two and c7.split == 1);
            // Mode 6 stays untouched (BN=32).
            const c6 = qwen4SmallMBlockConfig(6, fmt, m_mid, sh[0], sh[1]).?;
            try std.testing.expect(c6.bn == 32);
        }
    }

    // M in [129, 256]: (12288, 2048) and (9856, 2048) -> BM=64, BN=128, NSG=8, swz=3, two=true, split=1.
    for ([_][2]c_int{ .{ 12288, 2048 }, .{ 9856, 2048 } }) |sh| {
        for ([_]c_int{ 129, 192, 256 }) |m_mid| {
            const c7 = qwen4SmallMBlockConfig(7, fmt, m_mid, sh[0], sh[1]).?;
            try std.testing.expect(c7.bm == 64 and c7.bn == 128 and c7.nsg == 8 and c7.swz == 3 and c7.two and c7.split == 1);
            try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, m_mid, sh[0], sh[1]));
        }
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(7, fmt, 257, sh[0], sh[1]));
    }
}

test "turbonax tune: Wave 20 B=64 M=160..256 granular dense env gates (QKV BM256 and OUT split-K)" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const fmt = F{ .h = 256, .scale = .block, .b = 256 };
    defer setB64DenseQkvBm256Override(null);
    defer setB64DenseOutSplit2Override(null);
    defer setSmallMBlkMaxMOverride(null);
    defer setW28TuneFixOverride(null);
    setSmallMBlkMaxMOverride(512);
    setW28TuneFixOverride(false);

    // Default OFF (0): no overrides anywhere.
    setB64DenseQkvBm256Override(0);
    setB64DenseOutSplit2Override(0);
    for ([_]c_int{ 159, 160, 192, 256, 257 }) |mv| {
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(mv, 12288, 2048));
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(mv, 9856, 2048));
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(mv, 2048, 4096));
    }
    try std.testing.expectEqual(@as(c_int, 128), pick(&block_rows, "applegpu_g17d", .int8, 256, 12288, 2048).bm);
    try std.testing.expectEqual(@as(c_int, 32), qwen4SmallMBlockConfig(6, fmt, 256, 2048, 4096).?.bn);

    // TNX_B64_DENSE_QKV_BM256 = 1, 2, 3
    for ([_]u8{ 1, 2, 3 }) |qm| {
        setB64DenseQkvBm256Override(qm);
        for ([_]c_int{ 12288, 9856 }) |n_qkv| {
            try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(159, n_qkv, 2048));
            try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(257, n_qkv, 2048));
            for ([_]c_int{ 160, 192, 256 }) |mv| {
                const c_pick = pick(&block_rows, "applegpu_g17d", .int8, mv, n_qkv, 2048);
                const c_m6 = qwen4SmallMBlockConfig(6, fmt, mv, n_qkv, 2048).?;
                try std.testing.expectEqual(c_pick.bm, c_m6.bm);
                try std.testing.expectEqual(c_pick.bn, c_m6.bn);
                try std.testing.expectEqual(c_pick.nsg, c_m6.nsg);
                try std.testing.expectEqual(@as(c_int, 256), c_m6.bm);
                try std.testing.expectEqual(@as(c_int, 1), c_m6.split);
                const cap = @divExact(c_m6.bm * c_m6.bn, 32 * c_m6.nsg);
                try std.testing.expect(cap <= 64);
                if (qm == 1) {
                    try std.testing.expect(c_m6.bn == 64 and c_m6.nsg == 8);
                } else if (qm == 2) {
                    try std.testing.expect(c_m6.bn == 64 and c_m6.nsg == 16 and cap == 32);
                } else {
                    try std.testing.expect(c_m6.bn == 128 and c_m6.nsg == 16);
                }
            }
        }
        // Non-matching shapes stay untouched.
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(256, 2048, 2048));
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(256, 2048, 4096));
    }
    setB64DenseQkvBm256Override(0);

    // TNX_B64_DENSE_OUT_SPLIT2 = 1, 2, 3, 4
    for ([_]u8{ 1, 2, 3, 4 }) |om| {
        setB64DenseOutSplit2Override(om);
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(159, 2048, 4096));
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(257, 2048, 4096));
        for ([_]c_int{ 160, 192, 256 }) |mv| {
            const c_pick = pick(&block_rows, "applegpu_g17d", .int8, mv, 2048, 4096);
            const c_m6 = qwen4SmallMBlockConfig(6, fmt, mv, 2048, 4096).?;
            try std.testing.expectEqual(c_pick.bm, c_m6.bm);
            try std.testing.expectEqual(c_pick.bn, c_m6.bn);
            try std.testing.expectEqual(c_pick.nsg, c_m6.nsg);
            try std.testing.expectEqual(c_pick.split, c_m6.split);
            const cap = @divExact(c_m6.bm * c_m6.bn, 32 * c_m6.nsg);
            try std.testing.expect(cap <= 64);
            try std.testing.expect(@rem(@as(c_int, 4096), c_m6.split) == 0);
            try std.testing.expect(@rem(@divExact(@as(c_int, 4096), c_m6.split), c_m6.fb) == 0);
            if (om == 1) {
                try std.testing.expect(c_m6.bm == 128 and c_m6.bn == 64 and c_m6.nsg == 8 and c_m6.split == 2);
            } else if (om == 2) {
                try std.testing.expect(c_m6.bm == 256 and c_m6.bn == 64 and c_m6.nsg == 8 and c_m6.split == 2);
            } else if (om == 3) {
                try std.testing.expect(c_m6.bm == 256 and c_m6.bn == 64 and c_m6.nsg == 8 and c_m6.split == 4);
            } else {
                try std.testing.expect(c_m6.bm == 256 and c_m6.bn == 32 and c_m6.nsg == 8 and c_m6.split == 2);
            }
        }
        try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(256, 12288, 2048));
    }
}

test "turbonax tune: Wave 28B TNX_W28_TUNE_FIX dense tile cliff fixes" {
    const F = @import("w8a8/w8a8_block_f64.zig").Format;
    const fmt = F{ .h = 256, .scale = .block, .b = 256 };
    defer setW28TuneFixOverride(null);
    defer setB64DenseQkvBm256Override(null);
    defer setB64DenseOutSplit2Override(null);
    defer setSmallMBlkMaxMOverride(null);
    setSmallMBlkMaxMOverride(512);
    setB64DenseQkvBm256Override(0);

    // Default OFF: M=257..320 returns null from b64DenseOverrideConfig; mode=6 out_proj 65..159 stays split=1;
    // mode=6 (12288, 2048) 65..128 stays BM=64.
    setW28TuneFixOverride(false);
    setB64DenseOutSplit2Override(1);
    try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(257, 2048, 4096));
    try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(320, 2048, 4096));
    const op6_off = qwen4SmallMBlockConfig(6, fmt, 128, 2048, 4096).?;
    try std.testing.expect(op6_off.bm == 64 and op6_off.bn == 32 and op6_off.nsg == 4 and op6_off.split == 1);
    const gdn6_off = qwen4SmallMBlockConfig(6, fmt, 128, 12288, 2048).?;
    try std.testing.expect(gdn6_off.bm == 64 and gdn6_off.bn == 64 and gdn6_off.nsg == 4 and gdn6_off.split == 1);

    // Enabled ON:
    // (a) b64DenseOverrideConfig extends to M <= 320 (W=5, B=64 -> BM=128, BN=64, NSG=8, split=2).
    setW28TuneFixOverride(true);
    try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(159, 2048, 4096));
    try std.testing.expectEqual(@as(?Config, null), b64DenseOverrideConfig(321, 2048, 4096));
    for ([_]c_int{ 160, 256, 257, 320 }) |m_out| {
        const c_pick = pick(&block_rows, "applegpu_g17d", .int8, m_out, 2048, 4096);
        const c_m6 = qwen4SmallMBlockConfig(6, fmt, m_out, 2048, 4096).?;
        try std.testing.expectEqual(c_pick.bm, c_m6.bm);
        try std.testing.expectEqual(c_pick.bn, c_m6.bn);
        try std.testing.expectEqual(c_pick.nsg, c_m6.nsg);
        try std.testing.expectEqual(c_pick.split, c_m6.split);
        try std.testing.expect(c_m6.bm == 128 and c_m6.bn == 64 and c_m6.nsg == 8 and c_m6.split == 2);
    }

    // (a2) mode=6 out_proj (2048, 4096) at 65 <= M <= 159 uses BM=64, BN=32, NSG=4, split=2 (256 TGs = 3.2 waves).
    for ([_]c_int{ 65, 76, 96, 124, 128, 159 }) |m_mid| {
        const c_op = qwen4SmallMBlockConfig(6, fmt, m_mid, 2048, 4096).?;
        try std.testing.expect(c_op.bm == 64 and c_op.bn == 32 and c_op.nsg == 4 and c_op.swz == 3 and !c_op.two and c_op.split == 2);
        const cap = @divExact(c_op.bm * c_op.bn, 32 * c_op.nsg);
        try std.testing.expect(cap >= 8 and cap <= 32);
        try std.testing.expect(@rem(@as(c_int, 4096), c_op.split) == 0);
        try std.testing.expect(@rem(@divExact(@as(c_int, 4096), c_op.split), c_op.fb) == 0);
        // mode=5 stays untouched (split=1).
        const c_op5 = qwen4SmallMBlockConfig(5, fmt, m_mid, 2048, 4096).?;
        try std.testing.expect(c_op5.bm == 64 and c_op5.bn == 32 and c_op5.nsg == 4 and c_op5.split == 1);
    }

    // (b) mode=6 GDN in_proj_qkvz (12288, 2048) at 65 <= M <= 128 returns null -> falls through to block_rows BM=128.
    for ([_]c_int{ 65, 76, 96, 124, 128 }) |m_gdn| {
        try std.testing.expectEqual(@as(?Config, null), qwen4SmallMBlockConfig(6, fmt, m_gdn, 12288, 2048));
        const c_br = pick(&block_rows, "applegpu_g17d", .int8, m_gdn, 12288, 2048);
        try std.testing.expect(c_br.bm == 128 and c_br.bn == 64 and c_br.nsg == 8 and c_br.swz == 3 and !c_br.two and c_br.split == 1);
        // mode=5 stays untouched; M <= 64 and (9856, 2048) stay untouched.
        const c_gdn5 = qwen4SmallMBlockConfig(5, fmt, m_gdn, 12288, 2048).?;
        try std.testing.expect(c_gdn5.bm == 64 and c_gdn5.bn == 64 and c_gdn5.nsg == 4 and c_gdn5.split == 1);
        const c_qk = qwen4SmallMBlockConfig(6, fmt, m_gdn, 9856, 2048).?;
        try std.testing.expect(c_qk.bm == 64 and c_qk.bn == 64 and c_qk.nsg == 4 and c_qk.split == 1);
    }
    const c_gdn64 = qwen4SmallMBlockConfig(6, fmt, 64, 12288, 2048).?;
    try std.testing.expect(c_gdn64.bm == 64 and c_gdn64.bn == 128 and c_gdn64.nsg == 8 and c_gdn64.split == 1);
}
