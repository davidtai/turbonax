//! TurboNAX's test root (`testModule` in build.zig): the MLX-free tests and, by name, the GPU tests and benches. Every
//! GPU test's name starts `gpu-nax:`; each one needs a NAX GPU and MLX linked, and skips elsewhere. A consumer that
//! runs them from its own test binary names the same functions (`turbonax.suite`, `turbonax.sweep`) in its own tests.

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

/// The square sizes of the format sweep, through the library's GEMM.
const square = [_]nax.suite.Shape{
    .{ .name = "4096 x 4096", .n = 4096, .k = 4096 },
    .{ .name = "8192 x 8192", .n = 8192, .k = 8192 },
};

test "gpu-nax: bench int8 square" {
    try nax.suite.benchShapes(.int8, "square", &square, &.{ 4096, 8192 });
}
test "gpu-nax: bench bf16 square" {
    try nax.suite.benchShapes(.bf16, "square", &square, &.{ 4096, 8192 });
}

test "gpu-nax: sat 01 bf16" {
    try nax.sweep.sat(nax.sweep.formats[0]);
}
test "gpu-nax: sat 02 half" {
    try nax.sweep.sat(nax.sweep.formats[1]);
}
test "gpu-nax: sat 03 int8" {
    try nax.sweep.sat(nax.sweep.formats[2]);
}
test "gpu-nax: sat 04 int8_int4" {
    try nax.sweep.sat(nax.sweep.formats[3]);
}
test "gpu-nax: sat 05 half_fp4" {
    try nax.sweep.sat(nax.sweep.formats[4]);
}
test "gpu-nax: sat 06 fp4_fp4" {
    try nax.sweep.sat(nax.sweep.formats[5]);
}
test "gpu-nax: sat 07 e4m3" {
    try nax.sweep.sat(nax.sweep.formats[6]);
}
test "gpu-nax: sat 08 e5m2" {
    try nax.sweep.sat(nax.sweep.formats[7]);
}
test "gpu-nax: sat 09 half_mxw" {
    try nax.sweep.sat(nax.sweep.formats[8]);
}
test "gpu-nax: sat 10 mxfp4" {
    try nax.sweep.sat(nax.sweep.formats[9]);
}
test "gpu-nax: sat 11 mlx" {
    try nax.sweep.mlxRef();
}

test "gpu-nax: peak 01 bf16" {
    try nax.sweep.peak(nax.sweep.formats[0]);
}
test "gpu-nax: peak 02 half" {
    try nax.sweep.peak(nax.sweep.formats[1]);
}
test "gpu-nax: peak 03 int8" {
    try nax.sweep.peak(nax.sweep.formats[2]);
}
test "gpu-nax: peak 04 int8_int4" {
    try nax.sweep.peak(nax.sweep.formats[3]);
}
test "gpu-nax: peak 05 half_fp4" {
    try nax.sweep.peak(nax.sweep.formats[4]);
}
test "gpu-nax: peak 06 fp4_fp4" {
    try nax.sweep.peak(nax.sweep.formats[5]);
}
test "gpu-nax: peak 07 e4m3" {
    try nax.sweep.peak(nax.sweep.formats[6]);
}
test "gpu-nax: peak 08 e5m2" {
    try nax.sweep.peak(nax.sweep.formats[7]);
}
test "gpu-nax: peak 09 half_mxw" {
    try nax.sweep.peak(nax.sweep.formats[8]);
}
test "gpu-nax: peak 10 mxfp4" {
    try nax.sweep.peak(nax.sweep.formats[9]);
}
