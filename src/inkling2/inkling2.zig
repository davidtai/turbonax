//! Inkling 2 Mini's NAX kernels outside mlx-serve's exact path, as their Metal texts (src/inkling2/), for a consumer
//! that launches them (CommunityServe's `inkling2_int8` accelerator):
//!   - `relnax`: the prompt's relative attention read on the tensor units (Stéphane Busso's), its bias made in f32
//!     inside the read: the same math as mlx-serve's `relattn_nax.metal` in another order.
//!   - `gate_mm`: a looped layer's message gates past 64 rows as one tiled f32 kernel on the matrix units.
//!   - the grouped int8 expert GEMM (`gqmm_*`) with Inkling's soft-capped SwiGLU-and-quantize epilogue (`act_*`), its
//!     input's 128-group quantizer (`i8_rows_entry` + `i8_rows`), and the sorted experts' tile scan (`tile_scan`).
//!   - the bundled drafter's int8 Markov fold (`markov_*`).
//! Every text is mlx-serve's, moved unchanged from ddalcu/mlx-serve#1401 (d163e053f), but `i8_rows_entry.metal`,
//! which reads stored rows into `i8_rows.metal`'s rule. MLX-free.

const std = @import("std");

/// The tensor ops' header and the held-element rule (src/mpp.metal): what the cooperative GEMM and its epilogues read
/// a destination's elements through.
pub const mpp_header = @embedFile("../mpp.metal");

/// The relative attention read; its header is `relnax_header`. Inputs q, k, v, rel, sinks, key_start, sizes, scale,
/// relp; output out [1, S, H, 128].
pub const relnax = @embedFile("relative_attention_nax.metal");
pub const relnax_header = @embedFile("../attention/nax_tiles.metal") ++ @embedFile("../attention/nax_attention.metal");
/// Zero columns the read's bias projection carries before distance 0, and after its last.
pub const relp_before = 128;
pub const relp_after = 64;
/// mlx-serve's mask over a few rows' relative bias (`relmask.metal`): the reference the read's test holds it to.
pub const relmask = @embedFile("relmask.metal");

/// The message gates; header `gate_mm_header`. Inputs A, MS, ST, F, G; output Y.
pub const gate_mm = @embedFile("gate_mm.metal");
pub const gate_mm_header = "#include <metal_simdgroup_matrix>\n";
/// Rows a threadgroup of the gate kernel takes.
pub const gate_mm_rows = 64;

/// The grouped int8 GEMM: a threadgroup's tile is `tile_m` rows of one expert by `tile_n` columns, K in steps of
/// `step_k`; each pair's sums scaled per K-group of both operands.
pub const gqmm = @embedFile("w8a8_gqmm.metal");
pub const gqmm_store = @embedFile("w8a8_gqmm_store.metal");
/// `gqmm`'s sums, the same bits, on one cooperative matrix op a tile; its epilogues read the sums by element.
pub const gqmm_coop = @embedFile("w8a8_gqmm_coop.metal");
pub const gqmm_coop_store = @embedFile("w8a8_gqmm_coop_store.metal");
pub const gqmm_inputs = [_][*:0]const u8{ "XQ", "XS", "W", "WS", "TILES", "TCOUNT", "RMAP", "AUX" };
pub const tile_m: c_int = 64;
pub const tile_n: c_int = 128;
pub const step_k: c_int = 64;

/// The gate_up epilogues: the soft-capped SwiGLU times the expert's scale, quantized for the down GEMM in groups of
/// `dn_group`.
pub const act = @embedFile("i8_gqmm_act.metal");
pub const act_coop = @embedFile("i8_gqmm_coop_act.metal");
/// The MLP input's int8 copy in groups of `gu_group`: the stored rows (`i8_rows_entry`) then the rule (`i8_rows`).
pub const rows_entry = @embedFile("i8_rows_entry.metal");
pub const rows_rule = @embedFile("i8_rows.metal");
pub const gu_group: c_int = 128;
pub const dn_group: c_int = 64;

/// Sorted expert ids into (row start, expert, rows, 0) tiles of at most BM rows. Inputs idx, params.
pub const tile_scan = @embedFile("tile_scan.metal");

/// The drafter's Markov chain on its int8 fold: one RNN step over a block's precomputed context, the fold a vocab
/// row, the pick; `markov_header` is MLX's argmax order.
pub const markov_header = @embedFile("markov_header.metal");
pub const markov_step_rnn = @embedFile("markov_step_rnn.metal");
pub const markov_fold_q8_row = @embedFile("markov_fold_q8_row.metal");
pub const markov_pick = @embedFile("markov_pick.metal");

/// Whether the grouped tiles take a bank of `n` rows over `k` inputs with scales in groups of `group`.
pub fn takes(k: u32, n: u32, group: u32) bool {
    return group > 0 and group % @as(u32, @intCast(step_k)) == 0 and k % group == 0 and n % @as(u32, @intCast(tile_n)) == 0;
}

/// An int8 bank copy's resident bytes: a byte a weight and an f32 scale a row and group.
pub fn bankBytes(experts: u64, n: u64, k: u64, group: u64) u64 {
    return experts * n * (k + 4 * (k / group));
}

test "inkling2: the grouped tiles take Inkling 2 Mini's expert shapes and bill its copies" {
    try std.testing.expect(takes(2304, 2 * 1152, gu_group) and takes(1152, 2304, dn_group));
    try std.testing.expect(!takes(2304, 2 * 1152 + 64, gu_group));
    try std.testing.expectEqual(@as(u64, 128 * 2304 * (1152 + 4 * 18)), bankBytes(128, 2304, 1152, 64));
}
