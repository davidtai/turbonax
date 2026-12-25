//! The `hint8-rf` pack's MLX-free tests (src/pack/): the reader's refusals, the files layer, a pack written and read
//! back, and the retrofit rows with their test vectors. A root under src/ so the retrofit reference reaches
//! the formats' oracle (src/w8a8/w8a8_block_f64.zig).

pub const retrofit = @import("pack/retrofit.zig");
pub const w8a8_block_f64 = @import("w8a8/w8a8_block_f64.zig");

test {
    _ = @import("pack/rf.zig");
    _ = @import("pack/files.zig");
    _ = @import("pack/writer.zig");
    _ = retrofit;
}
