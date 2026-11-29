//! TurboNAX's test root (`testModule` in build.zig): the MLX-free tests and, by name, the GPU correctness tests. Each
//! GPU test's name starts `gpu-nax:`; each one needs a NAX GPU and MLX linked, and skips elsewhere. A consumer that
//! runs them from its own test binary names the same functions (`turbonax.suite`) in its own tests.

const std = @import("std");
const nax = @import("root.zig");

test {
    _ = @import("tune.zig");
    _ = @import("host.zig");
}

test "gpu-nax: gemm int8 correct" {
    try nax.suite.correctness(.int8);
}
test "gpu-nax: gemm bf16 correct" {
    try nax.suite.correctness(.bf16);
}
test "gpu-nax: bmm bf16 correct" {
    try nax.batched_f64.correctness();
}
