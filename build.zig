//! TurboNAX as a package. Its module (src/root.zig) imports `std` and one module the consumer supplies,
//! `sdk`: a namespace with `mlx` (mlx-c's bindings, shaped as mlx-serve's `mlx/ffi.zig` declares them, with `check`
//! and `getShape`) and `mlx_device` (`naxAvailable()`). mlx-serve's plugin kit root has both. The package
//! exports no module (it would have no `sdk`); the consumer creates it over its own:
//!
//!     const dep = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
//!     const nax = b.createModule(.{ .root_source_file = dep.path("src/root.zig"), .target = target, .optimize = optimize,
//!         .imports = &.{.{ .name = "sdk", .module = kit_root }} });
//!     consumer.addImport("turbonax", nax);
//!
//! The correctness tests need a NAX GPU and MLX linked, so a consumer builds them over its own `sdk` with `testModule`
//! (src/tests.zig, every GPU test named `gpu-nax: ...`), or names `turbonax.suite`'s functions in its own test binary
//! (Zig runs only the tests of a binary's root module). `zig build test` here runs the MLX-free
//! tests (src/tune.zig, src/host.zig, src/digests.zig, src/pack/ by src/pack_test.zig, src/w8a8/w8a8_block_f64.zig,
//! src/w8a8/hint8_gemv_f64.zig), which need no `sdk`.
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const step = b.step("test", "Run the MLX-free tests (the tuning table's pick, the host references, dispatch flags, the kernel digests, the hint8-rf pack, the int8 formats' oracle, the HINT8 GEMV's float64 reference)");
    for ([_][]const u8{ "tune", "host", "dispatch_env", "digests", "pack_test" }) |name| {
        // The pack's files go through libc's stdio.
        const libc = std.mem.eql(u8, name, "pack_test");
        const t = b.addTest(.{ .name = name, .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("src/{s}.zig", .{name})), .target = target, .optimize = optimize, .link_libc = libc }) });
        const run = b.addRunArtifact(t);
        // The digests test walks src/ from the package root; the pack writer's test writes under .zig-cache/ there.
        run.setCwd(b.path("."));
        step.dependOn(&run.step);
    }
    // The int8 formats' host oracle and the HINT8 GEMV's float64 reference: MLX-free, their synthetic float64 tests.
    for ([_][]const u8{ "w8a8_block_f64", "hint8_gemv_f64" }) |name| {
        const t = b.addTest(.{ .name = name, .root_module = b.createModule(.{ .root_source_file = b.path(b.fmt("src/w8a8/{s}.zig", .{name})), .target = target, .optimize = optimize }) });
        step.dependOn(&b.addRunArtifact(t).step);
    }

    // Standalone Quicksilver dynamic kernel plugin (`zig build quicksilver-plugin` -> `zig-out/lib/libturbonax_qs.{dylib,so}`).
    // Zero MLX link dependency: implements `QS_PLUGIN_ABI_VERSION = 1` (`qs_plugin_init`, `qs_plugin_shutdown`).
    const qs_plugin_mod = b.createModule(.{
        .root_source_file = b.path("src/quicksilver_plugin.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const qs_plugin_lib = b.addLibrary(.{
        .name = "turbonax_qs",
        .linkage = .dynamic,
        .root_module = qs_plugin_mod,
    });
    const qs_plugin_step = b.step(
        "quicksilver-plugin",
        "Build the standalone Quicksilver dynamic plugin (zig-out/lib/libturbonax_qs.{dylib,so}, zero MLX dependency)",
    );
    qs_plugin_step.dependOn(&b.addInstallArtifact(qs_plugin_lib, .{}).step);

    const qs_plugin_test = b.addTest(.{
        .name = "quicksilver-plugin-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/quicksilver_plugin.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const run_qs_plugin_test = b.addRunArtifact(qs_plugin_test);
    const qs_plugin_test_step = b.step(
        "quicksilver-plugin-test",
        "Run headless unit tests for the standalone Quicksilver dynamic plugin",
    );
    qs_plugin_test_step.dependOn(&run_qs_plugin_test.step);
    step.dependOn(&run_qs_plugin_test.step);
}

/// The test root module (src/tests.zig) over the consumer's `sdk`, for a consumer's build.zig:
///
///     const nax_build = @import("turbonax");
///     const dep = b.dependency("turbonax", .{ .target = target, .optimize = optimize });
///     const t = b.addTest(.{ .name = "turbonax-test", .root_module = nax_build.testModule(b, dep, target, optimize, sdk) });
///
/// then link MLX (libmlx, libmlxc) and Metal to `t.root_module`.
pub fn testModule(b: *std.Build, dep: *std.Build.Dependency, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, sdk: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = dep.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "sdk", .module = sdk }},
    });
}
