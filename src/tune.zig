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
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 512, .cfg = .{ .mode = 0, .bm = 128, .bn = 128, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 6552, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 q4
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 5120, .cfg = .{ .mode = 0, .bm = 256, .bn = 128, .nsg = 16, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 6144, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 3072, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 o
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
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1088, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 k+kd/v+vd (padded)
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // inkling2 k+kd/v+vd
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 1056, .k = 2304, .m_min = 8192, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 2, .two = true, .split = 1 } }, // inkling2 k+kd/v+vd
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
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 16, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // dflash2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 256, .cfg = .{ .mode = 0, .bm = 128, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 o
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 1024, .cfg = .{ .mode = 0, .bm = 256, .bn = 64, .nsg = 8, .bk = 64, .swz = 3, .two = false, .split = 1 } }, // dflash2 o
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
    // Inkling 2 router ([M >= 1024, 2304] @ [128, 2304]^T): split-K saturates wide NAX cores.
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 2304, .m_min = 1024, .cfg = .{ .mode = 1, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 3, .two = false, .split = 2 } }, // router
    .{ .arch = "applegpu_g17d", .kind = .bf16, .n = 128, .k = 2304, .m_min = 4096, .cfg = .{ .mode = 0, .bm = 64, .bn = 128, .nsg = 4, .bk = 64, .swz = 0, .two = false, .split = 1 } }, // router (large M, no split-K)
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

/// The block-fold rows (`gemmI8Block`'s tile, kind int8, N and K the weight's), apart from the same-bits rows above:
/// a fold changes the output bits, so a fold tile is never a `gemmI8` row. Filled from the race (llm-test-infra
/// `races/inkling2.zig`), as `rows` is.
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
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 4096, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 13824, .k = 2304, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 16, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .n = 2304, .k = 6912, .m_min = 2048, .cfg = .{ .mode = 2, .bm = 256, .bn = 64, .nsg = 8, .swz = 3, .two = false } },
    // Generic fallbacks
    .{ .arch = "applegpu_g17d", .kind = .int8, .cfg = .{ .mode = 2, .bm = 64, .bn = 128, .nsg = 8, .swz = 0, .two = false } },
    .{ .arch = "applegpu_g17d", .kind = .int8, .m_min = 8192, .cfg = .{ .mode = 2, .bm = 128, .bn = 64, .nsg = 8, .swz = 3 } },
};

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

test "turbonax tune: every row in rows and block_rows satisfies K/split alignment and picks expected Inkling2/Vision/DFlash2 configs" {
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

    const arch = "applegpu_g17d";
    // Inkling 2 w6 (padded and unpadded)
    for ([_]c_int{ 8640, 8600 }) |w6_n| {
        const c32 = pick(&rows, arch, .int8, 32, w6_n, 2304);
        try std.testing.expect(c32.bm == 64 and c32.bn == 128 and c32.nsg == 4 and c32.swz == 0 and c32.split == 1);
        const c256 = pick(&rows, arch, .int8, 256, w6_n, 2304);
        try std.testing.expect(c256.bm == 64 and c256.bn == 128 and c256.nsg == 4 and c256.swz == 0 and c256.split == 1);
        const c512 = pick(&rows, arch, .int8, 512, w6_n, 2304);
        try std.testing.expect(c512.bm == 128 and c512.bn == 128 and c512.nsg == 8 and c512.swz == 3 and c512.split == 1);
        const c1024 = pick(&rows, arch, .int8, 1024, w6_n, 2304);
        try std.testing.expect(c1024.bm == 128 and c1024.bn == 128 and c1024.nsg == 8 and c1024.swz == 3 and c1024.split == 1);
        const c2048 = pick(&rows, arch, .int8, 2048, w6_n, 2304);
        try std.testing.expect(c2048.bm == 64 and c2048.bn == 128 and c2048.nsg == 4 and c2048.swz == 2 and c2048.two and c2048.split == 1);
        const c4096 = pick(&rows, arch, .int8, 4096, w6_n, 2304);
        try std.testing.expect(c4096.bm == 256 and c4096.bn == 64 and c4096.nsg == 8 and c4096.swz == 3 and !c4096.two and c4096.split == 1);
        const c8192 = pick(&rows, arch, .int8, 8192, w6_n, 2304);
        try std.testing.expect(c8192.bm == 256 and c8192.bn == 64 and c8192.nsg == 8 and c8192.swz == 3 and !c8192.two and c8192.split == 1);
    }
    // Inkling 2 q4 (padded and unpadded)
    for ([_]c_int{ 6592, 6552 }) |q4_n| {
        const q32 = pick(&rows, arch, .int8, 32, q4_n, 2304);
        try std.testing.expect(q32.bm == 64 and q32.bn == 128 and q32.nsg == 4 and q32.swz == 0 and q32.split == 1);
        const q256 = pick(&rows, arch, .int8, 256, q4_n, 2304);
        try std.testing.expect(q256.bm == 64 and q256.bn == 128 and q256.nsg == 4 and q256.swz == 0 and q256.split == 1);
        const q512 = pick(&rows, arch, .int8, 512, q4_n, 2304);
        try std.testing.expect(q512.bm == 128 and q512.bn == 128 and q512.nsg == 8 and q512.swz == 3 and q512.split == 1);
        const q1024 = pick(&rows, arch, .int8, 1024, q4_n, 2304);
        try std.testing.expect(q1024.bm == 128 and q1024.bn == 128 and q1024.nsg == 8 and q1024.swz == 3 and q1024.split == 1);
        const q2048 = pick(&rows, arch, .int8, 2048, q4_n, 2304);
        try std.testing.expect(q2048.bm == 256 and q2048.bn == 128 and q2048.nsg == 16 and q2048.swz == 3 and q2048.split == 1);
        const q4096 = pick(&rows, arch, .int8, 4096, q4_n, 2304);
        try std.testing.expect(q4096.bm == 64 and q4096.bn == 128 and q4096.nsg == 4 and q4096.swz == 2 and q4096.two and q4096.split == 1);
        const q8192 = pick(&rows, arch, .int8, 8192, q4_n, 2304);
        try std.testing.expect(q8192.bm == 256 and q8192.bn == 64 and q8192.nsg == 8 and q8192.swz == 3 and !q8192.two and q8192.split == 1);
    }
    // Inkling 2 kv
    const kv256 = pick(&rows, arch, .int8, 256, 2048, 2304);
    try std.testing.expect(kv256.bm == 64 and kv256.bn == 128 and kv256.nsg == 8 and kv256.swz == 3 and kv256.two and kv256.split == 1);
    const kv1024 = pick(&rows, arch, .int8, 1024, 2048, 2304);
    try std.testing.expect(kv1024.bm == 128 and kv1024.bn == 128 and kv1024.nsg == 8 and kv1024.swz == 3 and kv1024.two and kv1024.split == 1);
    const kv2048 = pick(&rows, arch, .int8, 2048, 2048, 2304);
    try std.testing.expect(kv2048.bm == 256 and kv2048.bn == 128 and kv2048.nsg == 16 and kv2048.swz == 3 and kv2048.split == 1);
    const kv8192 = pick(&rows, arch, .int8, 8192, 2048, 2304);
    try std.testing.expect(kv8192.bm == 256 and kv8192.bn == 64 and kv8192.nsg == 8 and kv8192.swz == 0 and !kv8192.two and kv8192.split == 1);
    const kv5616 = pick(&rows, arch, .int8, 5616, 2048, 2304);
    try std.testing.expect(kv5616.bm == 64 and kv5616.bn == 128 and kv5616.nsg == 4 and kv5616.swz == 2 and kv5616.two and kv5616.split == 1);
    // Inkling 2 k/v
    const k2048 = pick(&rows, arch, .int8, 2048, 1024, 2304);
    try std.testing.expect(k2048.bm == 128 and k2048.bn == 128 and k2048.nsg == 8 and k2048.swz == 3 and k2048.two and k2048.split == 1);
    const k4096 = pick(&rows, arch, .int8, 4096, 1024, 2304);
    try std.testing.expect(k4096.bm == 64 and k4096.bn == 128 and k4096.nsg == 4 and k4096.swz == 2 and k4096.two and k4096.split == 1);
    const k5616 = pick(&rows, arch, .int8, 5616, 1024, 2304);
    try std.testing.expect(k5616.bm == 128 and k5616.bn == 64 and k5616.nsg == 8 and k5616.swz == 3 and !k5616.two and k5616.split == 1);
    const k8192 = pick(&rows, arch, .int8, 8192, 1024, 2304);
    try std.testing.expect(k8192.bm == 64 and k8192.bn == 128 and k8192.nsg == 4 and k8192.swz == 2 and k8192.two and k8192.split == 1);
    // Inkling 2 k+kd/v+vd (padded 1088)
    const kdp6693 = pick(&rows, arch, .int8, 6693, 1088, 2304);
    try std.testing.expect(kdp6693.bm == 256 and kdp6693.bn == 64 and kdp6693.nsg == 8 and kdp6693.swz == 0 and kdp6693.split == 1);
    // Inkling 2 v+vd
    const vvd32 = pick(&rows, arch, .int8, 32, 1056, 2304);
    try std.testing.expect(vvd32.bm == 64 and vvd32.bn == 128 and vvd32.nsg == 4 and vvd32.swz == 0 and vvd32.split == 1);
    const vvd256 = pick(&rows, arch, .int8, 256, 1056, 2304);
    try std.testing.expect(vvd256.bm == 128 and vvd256.bn == 64 and vvd256.nsg == 8 and vvd256.swz == 3 and vvd256.split == 1);
    const vvd1024 = pick(&rows, arch, .int8, 1024, 1056, 2304);
    try std.testing.expect(vvd1024.bm == 128 and vvd1024.bn == 64 and vvd1024.nsg == 8 and vvd1024.swz == 3 and vvd1024.split == 1);
    const vvd2048 = pick(&rows, arch, .int8, 2048, 1056, 2304);
    try std.testing.expect(vvd2048.bm == 256 and vvd2048.bn == 64 and vvd2048.nsg == 8 and vvd2048.swz == 3 and vvd2048.split == 1);
    const vvd4096 = pick(&rows, arch, .int8, 4096, 1056, 2304);
    try std.testing.expect(vvd4096.bm == 256 and vvd4096.bn == 64 and vvd4096.nsg == 8 and vvd4096.swz == 3 and vvd4096.split == 1);
    const vvd8192 = pick(&rows, arch, .int8, 8192, 1056, 2304);
    try std.testing.expect(vvd8192.bm == 64 and vvd8192.bn == 128 and vvd8192.nsg == 4 and vvd8192.swz == 2 and vvd8192.two and vvd8192.split == 1);
    // Inkling 2 kd/vd
    for ([_]c_int{ 32, 64 }) |kd_n| {
        const kd32 = pick(&rows, arch, .int8, 32, kd_n, 2304);
        try std.testing.expect(kd32.mode == 1 and kd32.bm == 64 and kd32.bn == 128 and kd32.nsg == 4 and kd32.split == 4);
        const kd256 = pick(&rows, arch, .int8, 256, kd_n, 2304);
        try std.testing.expect(kd256.mode == 1 and kd256.bm == 64 and kd256.bn == 128 and kd256.nsg == 4 and kd256.split == 4);
        const kd2048 = pick(&rows, arch, .int8, 2048, kd_n, 2304);
        try std.testing.expect(kd2048.mode == 0 and kd2048.bm == 128 and kd2048.bn == 64 and kd2048.nsg == 8 and kd2048.split == 2);
    }
    // Inkling 2 o
    const o32 = pick(&rows, arch, .int8, 32, 2304, 3072);
    try std.testing.expect(o32.bm == 64 and o32.bn == 128 and o32.nsg == 4 and o32.swz == 0 and o32.split == 1);
    const o256 = pick(&rows, arch, .int8, 256, 2304, 3072);
    try std.testing.expect(o256.bm == 128 and o256.bn == 64 and o256.nsg == 8 and o256.swz == 3 and o256.split == 1);
    const o1024 = pick(&rows, arch, .int8, 1024, 2304, 3072);
    try std.testing.expect(o1024.bm == 256 and o1024.bn == 64 and o1024.nsg == 8 and o1024.swz == 3 and o1024.split == 1);
    const o2048 = pick(&rows, arch, .int8, 2048, 2304, 3072);
    try std.testing.expect(o2048.bm == 256 and o2048.bn == 64 and o2048.nsg == 8 and o2048.swz == 3 and o2048.split == 1);
    const o4096 = pick(&rows, arch, .int8, 4096, 2304, 3072);
    try std.testing.expect(o4096.bm == 256 and o4096.bn == 64 and o4096.nsg == 8 and o4096.swz == 3 and o4096.split == 1);
    const o6693 = pick(&rows, arch, .int8, 6693, 2304, 3072);
    try std.testing.expect(o6693.bm == 64 and o6693.bn == 128 and o6693.nsg == 4 and o6693.swz == 2 and o6693.two and o6693.split == 1);
    const o8192 = pick(&rows, arch, .int8, 8192, 2304, 3072);
    try std.testing.expect(o8192.bm == 64 and o8192.bn == 128 and o8192.nsg == 4 and o8192.swz == 2 and o8192.two and o8192.split == 1);
    // Vision
    const vis32 = pick(&rows, arch, .int8, 32, 3072, 1024);
    try std.testing.expect(vis32.bm == 128 and vis32.bn == 64 and vis32.nsg == 8 and vis32.swz == 0 and vis32.split == 1);
    const vis256 = pick(&rows, arch, .int8, 256, 4096, 4096);
    try std.testing.expect(vis256.bm == 128 and vis256.bn == 64 and vis256.nsg == 8 and vis256.swz == 0 and vis256.split == 1);
    const vis2048 = pick(&rows, arch, .int8, 2048, 2304, 4096);
    try std.testing.expect(vis2048.bm == 256 and vis2048.bn == 64 and vis2048.nsg == 8 and vis2048.swz == 3 and vis2048.split == 1);
    // DFlash2 fc / down / qkv / lm_head
    const fc32 = pick(&rows, arch, .int8, 32, 2304, 9216);
    try std.testing.expect(fc32.bm == 64 and fc32.bn == 128 and fc32.split == 4);
    const fc256 = pick(&rows, arch, .int8, 256, 2304, 9216);
    try std.testing.expect(fc256.bm == 128 and fc256.bn == 64 and fc256.split == 2);
    const fc2048 = pick(&rows, arch, .int8, 2048, 2304, 9216);
    try std.testing.expect(fc2048.bm == 256 and fc2048.bn == 64 and fc2048.split == 1);
    const down256 = pick(&rows, arch, .int8, 256, 2304, 6912);
    try std.testing.expect(down256.bm == 128 and down256.bn == 64 and down256.split == 2);
    const dfqkv32 = pick(&rows, arch, .int8, 32, 6144, 2304);
    try std.testing.expect(dfqkv32.bm == 64 and dfqkv32.bn == 128 and dfqkv32.split == 1);
    const lmh256 = pick(&rows, arch, .int8, 256, 201024, 2304);
    try std.testing.expect(lmh256.bm == 128 and lmh256.bn == 128 and lmh256.nsg == 8 and lmh256.swz == 3 and lmh256.split == 1);
    const lmh2048 = pick(&rows, arch, .int8, 2048, 201024, 2304);
    try std.testing.expect(lmh2048.bm == 256 and lmh2048.bn == 128 and lmh2048.nsg == 16 and lmh2048.swz == 3 and lmh2048.split == 1);
    const lmh8192 = pick(&rows, arch, .int8, 8192, 201024, 2304);
    try std.testing.expect(lmh8192.bm == 256 and lmh8192.bn == 128 and lmh8192.nsg == 16 and lmh8192.swz == 0 and lmh8192.split == 1);
    // block_rows tiers + untabled fallback
    const blk32 = pick(&block_rows, arch, .int8, 32, 8640, 2304);
    try std.testing.expect(blk32.mode == 2 and blk32.bm == 128 and blk32.bn == 64 and blk32.swz == 3);
    const blk256 = pick(&block_rows, arch, .int8, 256, 2304, 9216);
    try std.testing.expect(blk256.mode == 2 and blk256.bm == 128 and blk256.bn == 64 and blk256.swz == 3);
    const blk2048 = pick(&block_rows, arch, .int8, 2048, 4096, 4096);
    try std.testing.expect(blk2048.mode == 2 and blk2048.bm == 256 and blk2048.bn == 64 and blk2048.swz == 3);
    const blk_fb = pick(&block_rows, arch, .int8, 32, 999, 2304);
    try std.testing.expect(blk_fb.mode == 2 and blk_fb.bm == 64 and blk_fb.bn == 128 and blk_fb.nsg == 8 and blk_fb.swz == 0 and !blk_fb.two);
    // Inkling 2 bf16 router (n = 128, k = 2304, m >= 1024) vs smaller-M generic fallback
    const rt512 = pick(&rows, arch, .bf16, 512, 128, 2304);
    try std.testing.expect(rt512.split == 1 and rt512.bm == 64 and rt512.bn == 128);
    for ([_]c_int{ 1024, 2048 }) |rt_m| {
        const rt = pick(&rows, arch, .bf16, rt_m, 128, 2304);
        try std.testing.expect(rt.mode == 1 and rt.bm == 64 and rt.bn == 128 and rt.nsg == 4 and rt.bk == 64 and rt.swz == 3 and !rt.two and rt.split == 2);
    }
    for ([_]c_int{ 4096, 8192, 13312 }) |rt_m| {
        const rt = pick(&rows, arch, .bf16, rt_m, 128, 2304);
        try std.testing.expect(rt.mode == 0 and rt.bm == 64 and rt.bn == 128 and rt.nsg == 4 and rt.bk == 64 and rt.swz == 0 and !rt.two and rt.split == 1);
    }
}
