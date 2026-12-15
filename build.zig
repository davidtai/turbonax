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
//! `zig build test` runs the MLX-free tests (src/tune.zig, src/host.zig, src/digests.zig, src/pack/ by
//! src/pack_test.zig, src/w8a8/w8a8_block_f64.zig, src/w8a8/hint8_gemv_f64.zig), which need no `sdk`.
//!
//! The GPU suite (src/tests.zig, every test named `gpu-nax: ...`) builds over the mlx-serve plugin kit pinned in
//! build.zig.zon (`mlx_serve_kit`, lazy: only `-Dsuite` fetches it), whose own `kitModule` makes the graph:
//!
//!     zig build suite-check -Dsuite                   compile the suite, no binary, no MLX (the PR gate)
//!     zig build suite -Dsuite -Dmlx-lib=<dir>          run it on a NAX GPU, linking libmlx and libmlxc from <dir>
//!
//! `suite` refuses an MLX build whose stamp (`<dir>/../.version`) differs from the kit's `mlx.version` in `mlx`, `mlxc`
//! or `patch`. `-Dsuite-filter=<text>` keeps only the tests whose names hold <text> (both steps). A change that uses a
//! new `sdk` member moves the pin, in the same change, to a kit that has it.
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

    const suite_step = b.step("suite", "Run the GPU suite (src/tests.zig) over the pinned kit: -Dsuite -Dmlx-lib=<dir with libmlx, libmlxc; its ../.version>");
    const check_step = b.step("suite-check", "Compile the GPU suite over the pinned kit, no binary and no MLX: -Dsuite");
    const fetch = b.option(bool, "suite", "Fetch the pinned kit (build.zig.zon mlx_serve_kit) for the suite steps") orelse false;
    const opts: SuiteOptions = .{
        .target = target,
        .optimize = optimize,
        .slow_tests = b.option(bool, "slow-tests", "The suite also runs the tests that need tens of GB of Metal memory") orelse false,
    };
    const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding libmlx.dylib and libmlxc.dylib, with the MLX build stamp at ../.version");
    const only = b.option([]const u8, "suite-filter", "Build and run only the suite tests whose names hold this text");
    const filters: []const []const u8 = if (only) |f| b.dupeStrings(&.{f}) else &.{};
    if (!fetch) {
        const fail = b.addFail("the suite steps build over the pinned kit, which only -Dsuite fetches");
        suite_step.dependOn(&fail.step);
        check_step.dependOn(&fail.step);
        return;
    }
    // Never installed or run, so the compile emits no binary and links nothing.
    const check_root = suiteOf(b, b, opts) orelse return;
    check_step.dependOn(&b.addTest(.{ .name = "turbonax-suite-check", .root_module = check_root, .filters = filters }).step);

    const lib = mlx_lib orelse {
        suite_step.dependOn(&b.addFail("zig build suite needs -Dmlx-lib=<dir with libmlx and libmlxc>").step);
        return;
    };
    const kit = b.dependencyLazy("mlx_serve_kit", .{}) catch return;
    if (mlxStampRefusal(b, kit, lib)) |why| {
        suite_step.dependOn(&b.addFail(why).step);
        return;
    }
    const root = suiteOf(b, b, opts) orelse return;
    root.addLibraryPath(.{ .cwd_relative = lib });
    root.addRPath(.{ .cwd_relative = lib });
    root.linkSystemLibrary("mlxc", .{});
    root.linkSystemLibrary("mlx", .{});
    for ([_][]const u8{ "CoreFoundation", "IOKit", "Metal", "Foundation" }) |f| root.linkFramework(f, .{});
    const run = b.addRunArtifact(b.addTest(.{ .name = "turbonax-suite", .root_module = root, .filters = filters }));
    run.has_side_effects = true;
    suite_step.dependOn(&run.step);
}

pub const SuiteOptions = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    /// The tests that need tens of GB of Metal memory run (gather.zig's real bank shapes).
    slow_tests: bool = false,
};

/// The GPU suite's root module (src/tests.zig) over the kit TurboNAX pins, for a consumer's build.zig (the races):
///
///     const nax_build = @import("turbonax");
///     const dep = b.dependency("turbonax", .{});
///     const root = nax_build.suiteModule(b, dep, .{ .target = target, .optimize = optimize }) orelse return;
///
/// then link MLX (libmlx, libmlxc) and Metal to `root`. `root.import_table.get("turbonax")` is TurboNAX's module and its
/// `sdk` import the kit's. Null until the kit is fetched: `zig build` then fetches it and configures again.
pub fn suiteModule(b: *std.Build, turbonax_dep: *std.Build.Dependency, opts: SuiteOptions) ?*std.Build.Module {
    return suiteOf(b, turbonax_dep.builder, opts);
}

/// `owner` is TurboNAX's own builder: the kit is its dependency, resolved through this build.zig (`@This()`).
fn suiteOf(b: *std.Build, owner: *std.Build, opts: SuiteOptions) ?*std.Build.Module {
    const kit_build = owner.lazyImport(@This(), "mlx_serve_kit") orelse return null;
    const kit = owner.dependencyLazy("mlx_serve_kit", .{}) catch return null;
    const options = b.addOptions();
    options.addOption(bool, "slow_tests", opts.slow_tests);
    const nax = b.createModule(.{
        .root_source_file = owner.path("src/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "build_options", .module = options.createModule() }},
    });
    // The kit's module over this TurboNAX: `nax` imports it as `sdk`, and the kit compiles no TurboNAX of its own.
    _ = kit_build.kitModule(b, kit, opts.target, opts.optimize, nax);
    return b.createModule(.{
        .root_source_file = owner.path("src/tests.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "turbonax", .module = nax }},
    });
}

/// Why the MLX build at `lib` cannot run the suite over `kit`, or null: the stamp `scripts/build-mlx.sh` writes
/// (`<lib>/../.version`, "mlx=<sha> mlxc=<sha> patch=<sha> target=<v>") must equal the kit's `mlx.version` in `mlx`,
/// `mlxc` and `patch`. A mismatched libmlx links cleanly and then fails at run time.
fn mlxStampRefusal(b: *std.Build, kit: *std.Build.Dependency, lib: []const u8) ?[]const u8 {
    const lib_stamp_path = b.pathJoin(&.{ lib, "..", ".version" });
    b.dependOnFileContents(.{ .cwd_relative = lib_stamp_path });
    b.dependOnFileContents(kit.path("mlx.version"));
    const io = b.graph.io;
    const kit_stamp_path = kit.builder.root.joinString(b.allocator, "mlx.version") catch @panic("OOM");
    const kit_stamp = std.Io.Dir.cwd().readFileAlloc(io, kit_stamp_path, b.allocator, .limited(4096)) catch |e|
        return b.fmt("cannot read the kit's MLX stamp {s}: {t}", .{ kit_stamp_path, e });
    const lib_stamp = std.Io.Dir.cwd().readFileAlloc(io, lib_stamp_path, b.allocator, .limited(4096)) catch |e|
        return b.fmt("-Dmlx-lib={s}: cannot read its MLX build stamp {s}: {t}", .{ lib, lib_stamp_path, e });
    for ([_][]const u8{ "mlx", "mlxc", "patch" }) |key| {
        const want = stampField(kit_stamp, key) orelse "(none)";
        const have = stampField(lib_stamp, key) orelse "(none)";
        if (!std.mem.eql(u8, want, have) or std.mem.eql(u8, want, "(none)"))
            return b.fmt("-Dmlx-lib={s} is MLX build {s}={s}, the kit pins {s}={s} ({s} against the kit's {s})", .{
                lib, key, have, key, want, lib_stamp_path, kit_stamp_path,
            });
    }
    return null;
}

fn stampField(stamp: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeAny(u8, stamp, " \t\r\n");
    while (it.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        if (std.mem.eql(u8, kv[0..eq], key)) return kv[eq + 1 ..];
    }
    return null;
}
