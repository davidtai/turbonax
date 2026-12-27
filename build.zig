//! TurboNAX as a package.
//!
//! Coexists v1 (`src/`) and incremental v2 composable Metal 4.0 kernel-group DAGs (`groups/`):
//! - `zig build test`: MLX-free v1 host tests + v2 PR 1 host tests + generated served-dispatch table
//!   freshness/self-test + Metal 4.0 AIR zero-overhead proof & all-shader lint.
//! - `zig build gpu-gates-compile` (or `-Dsuite`): compile every GPU gate and parity test binary
//!   registered in `build.zig` without executing them (offline).
//! - `zig build gpu-pr1-compile`: compile the PR 1 per-row GPU gate without executing it (offline).
//! - `zig build gpu-pr1-parity -Dsuite` (or `-Dv1-kit=<dir>`): run per-row 0-ULP + f64 oracle + GPU
//!   kernel mutants across all covered v2 rows (GDN L16 `decode_replay` requires the pinned kit).
//! - `zig build gpu-pr1-gate -Dsuite` (or `-Dv1-kit=<dir>`): run per-row 0-ULP + count-weighted A/B/B/A
//!   against verbatim v1 Metal sources + `f64` oracle parity (GDN L16 requires the pinned kit).
//! - `zig build suite-check -Dsuite` / `zig build suite -Dsuite -Dmlx-lib=<dir>`: existing v1 MLX suite.
const std = @import("std");

fn collectTrackedDirFiles(
    b: *std.Build,
    sub_path: []const u8,
) []const []const u8 {
    const clean_sub = std.mem.trimEnd(u8, sub_path, "/");
    const open_sub = if (clean_sub.len == 0) "." else clean_sub;
    var dir = b.root.root_dir.handle.openDir(b.graph.io, open_sub, .{ .iterate = true }) catch |err| {
        std.debug.panic("failed to open {s}: {s}", .{ open_sub, @errorName(err) });
    };
    defer dir.close(b.graph.io);

    const has_prefix = clean_sub.len > 0 and !std.mem.eql(u8, clean_sub, ".");
    b.dependOnDirectoryContents(b.path(open_sub));

    var files: std.ArrayList([]const u8) = .empty;
    var walker = dir.walk(b.allocator) catch @panic("OOM");
    defer walker.deinit();
    while (walker.next(b.graph.io) catch |err| std.debug.panic("walk {s} failed: {s}", .{ open_sub, @errorName(err) })) |ent| {
        if (ent.kind != .file and ent.kind != .directory) continue;
        const normalized = b.allocator.dupe(u8, ent.path) catch @panic("OOM");
        for (normalized) |*c| {
            if (c.* == '\\') c.* = '/';
        }
        const full = if (has_prefix) b.fmt("{s}/{s}", .{ clean_sub, normalized }) else normalized;
        if (ent.kind == .directory) {
            b.dependOnDirectoryContents(b.path(full));
        } else {
            files.append(b.allocator, full) catch @panic("OOM");
        }
    }

    std.mem.sort([]const u8, files.items, {}, struct {
        fn less(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.less);
    return files.items;
}

fn hasAnySuffix(path: []const u8, suffixes: []const []const u8) bool {
    for (suffixes) |s| {
        if (std.mem.endsWith(u8, path, s)) return true;
    }
    return false;
}

fn addTrackedFileInputs(
    b: *std.Build,
    run: *std.Build.Step.Run,
    files: []const []const u8,
    suffixes: []const []const u8,
) void {
    for (files) |rel| {
        if (hasAnySuffix(rel, suffixes)) {
            run.addFileInput(b.path(rel));
        }
    }
}

fn addStrictTest(b: *std.Build, options: std.Build.TestOptions) *std.Build.Step.Compile {
    var opts = options;
    opts.test_runner = .{
        .path = b.path("tools/strict_test_runner.zig"),
        .mode = .server,
    };
    return b.addTest(opts);
}

const qs_fusion_kernel_units = [_][]const u8{
    "packages/groups/fusion/kernels/map_core.qkh.hpp",
    "packages/groups/fusion/kernels/drf04_hooks.qkh.hpp",
    "packages/groups/fusion/kernels/head_norm_rope_core.qkh.hpp",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "Pass through to Quicksilver's AOT Metal shader precompiler (default: false)",
    ) orelse false;
    const v2_filter = b.option([]const u8, "filter", "Run only v2/PR1 tests whose names contain this text");
    const v2_filters: []const []const u8 = if (v2_filter) |f| b.dupeStrings(&.{f}) else &.{};

    const src_files = collectTrackedDirFiles(b, "src");
    const groups_files = collectTrackedDirFiles(b, "groups");

    const sign_lut_mod = b.createModule(.{
        .root_source_file = b.path("groups/common/sign_lut.zig"),
        .target = target,
        .optimize = optimize,
    });
    const refusal_grid_mod = b.createModule(.{
        .root_source_file = b.path("groups/common/refusal_grid.zig"),
        .target = target,
        .optimize = optimize,
    });
    const pkg_d_v1_refusal_mod = b.createModule(.{
        .root_source_file = b.path("src/pkg_d_v1_refusal.zig"),
        .target = target,
        .optimize = optimize,
    });
    const hint8_format_mod = b.createModule(.{
        .root_source_file = b.path("groups/quant/src/hint8_format.zig"),
        .target = target,
        .optimize = optimize,
    });
    const w8a8_block_f64_mod = b.createModule(.{
        .root_source_file = b.path("tests/ref/w8a8_block_f64.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "hint8_format", .module = hint8_format_mod }},
    });
    const retrofit_mod = b.createModule(.{
        .root_source_file = b.path("tests/ref/retrofit.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "hint8_format", .module = hint8_format_mod },
            .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
        },
    });

    const step = b.step("test", "Run all MLX-free v1 + v2 PR 1 host tests, table checks, and Metal 4.0 AIR lint");
    for ([_][]const u8{ "tune", "host", "dispatch_env", "digests" }) |name| {
        const mod = b.createModule(.{
            .root_source_file = b.path(b.fmt("src/{s}.zig", .{name})),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
                .{ .name = "retrofit", .module = retrofit_mod },
                .{ .name = "sign_lut", .module = sign_lut_mod },
            },
        });
        mod.addAnonymousImport("mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });
        const t = addStrictTest(b, .{ .name = name, .root_module = mod });
        const run = b.addRunArtifact(t);
        run.setCwd(b.path("."));
        if (std.mem.eql(u8, name, "digests")) {
            addTrackedFileInputs(b, run, src_files, &.{ ".metal", ".qkh.hpp" });
            addTrackedFileInputs(b, run, groups_files, &.{ ".metal", ".qkh.hpp" });
            run.addFileInput(b.path("NOTICE"));
            run.addFileInput(b.path("LICENSE-MIT"));
            run.addFileInput(b.path("build.zig.zon"));
        }
        step.dependOn(&run.step);
    }
    {
        // The v1 kernel texts that the gates keep as their bit reference. The test walks most of the tree, so it
        // always runs.
        const run = b.addRunArtifact(addStrictTest(b, .{
            .name = "v1-reference",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tests/v1_reference_test.zig"),
                .target = target,
                .optimize = optimize,
            }),
        }));
        run.setCwd(b.path("."));
        run.has_side_effects = true;
        step.dependOn(&run.step);
    }
    {
        const t = addStrictTest(b, .{
            .name = "hint8_gemv_f64",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/w8a8/hint8_gemv_f64.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod }},
            }),
        });
        step.dependOn(&b.addRunArtifact(t).step);
    }

    // ── v2 Composable KGDAG Build-Time Generation, AIR Lint, and PR 1 Harness ──
    const qs_dep = b.dependency("quicksilver", .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = precompile_metal,
    });
    const qs_mod = qs_dep.module("quicksilver");
    const qmlx_mod = qs_dep.module("quickmlx");
    const fusion_mod = qs_dep.module("quickgroup_fusion");
    const ops_host_mod = qs_dep.module("quickgroup_ops_host");

    const host_target = b.graph.host;
    // Build turbonax-fusion-gen and its graph modules in debug mode: it runs once for <1s,
    // while ReleaseFast spends minutes optimizing 400+ comptime-instantiated graph writers.
    const qs_host_dep = b.dependency("quicksilver", .{
        .target = host_target,
        .optimize = .debug,
        .@"precompile-metal" = false,
    });
    const fusion_host_mod = qs_host_dep.module("quickgroup_fusion");

    const quant_decoder_hooks_host_mod = b.createModule(.{
        .root_source_file = b.path("groups/quant/src/decoder_hooks.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });
    const nax_int8_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/nax_int8/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_host_mod },
        },
    });
    const qsa_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/qsa/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_host_mod },
        },
    });
    const gdn_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/gdn/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_host_mod },
        },
    });
    const hc_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/hc/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_host_mod },
        },
    });
    const dense_int8_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/dense_int8/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });
    const quant_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/quant/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{
            .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_host_mod },
        },
    });
    const dflash2_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/dflash2/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });
    const nax_bf16_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/nax_bf16/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });
    const gemm_gather_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/gemm_gather/src/graphs.zig"),
        .target = host_target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });
    const attn_host_graphs = b.createModule(.{
        .root_source_file = b.path("groups/attn/src/graphs.zig"),
        .target = host_target,
        .optimize = .debug,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_host_mod }},
    });

    const sign_lut_host_mod = b.createModule(.{
        .root_source_file = b.path("groups/common/sign_lut.zig"),
        .target = host_target,
        .optimize = .debug,
    });

    const served_table_host_mod = b.createModule(.{
        .root_source_file = b.path("tests/generated_served_dispatch_table.zig"),
        .target = host_target,
        .optimize = .debug,
    });

    const fusion_gen_exe = b.addExecutable(.{
        .name = "turbonax-fusion-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_fusion_gen.zig"),
            .target = host_target,
            .optimize = .debug,
            .imports = &.{
                .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
                .{ .name = "nax_int8_graphs", .module = nax_int8_host_graphs },
                .{ .name = "qsa_graphs", .module = qsa_host_graphs },
                .{ .name = "gdn_graphs", .module = gdn_host_graphs },
                .{ .name = "hc_graphs", .module = hc_host_graphs },
                .{ .name = "dense_int8_graphs", .module = dense_int8_host_graphs },
                .{ .name = "quant_graphs", .module = quant_host_graphs },
                .{ .name = "dflash2_graphs", .module = dflash2_host_graphs },
                .{ .name = "nax_bf16_graphs", .module = nax_bf16_host_graphs },
                .{ .name = "gemm_gather_graphs", .module = gemm_gather_host_graphs },
                .{ .name = "attn_graphs", .module = attn_host_graphs },
                .{ .name = "sign_lut", .module = sign_lut_host_mod },
                .{ .name = "served_dispatch_table", .module = served_table_host_mod },
            },
        }),
    });

    const gen_cmd = b.addRunArtifact(fusion_gen_exe);
    gen_cmd.setName("turbonax-fusion-gen");
    const gen_out_dir = gen_cmd.addOutputDirectoryArg("turbonax_fusion_generated");
    gen_cmd.addFileArg(qs_dep.namedLazyPath("qs_kernel_h"));
    gen_cmd.addFileArg(b.path("groups/common/mpp.metal"));
    for (groups_files) |rel| {
        if (std.mem.endsWith(u8, rel, ".qkh.hpp")) {
            gen_cmd.addFileArg(b.path(rel));
        }
    }
    for (qs_fusion_kernel_units) |rel| gen_cmd.addFileArg(qs_dep.path(rel));

    const fusion_gen_mod = b.createModule(.{
        .root_source_file = gen_out_dir.path(b, "turbonax_fusion_generated.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const fc_pipeline_mod = b.createModule(.{
        .root_source_file = b.path("groups/common/fc_pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });

    const quant_decoder_hooks_mod = b.createModule(.{
        .root_source_file = b.path("groups/quant/src/decoder_hooks.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quickgroup_fusion", .module = fusion_mod }},
    });
    const nax_bf16_mod = b.addModule("turbonax_nax_bf16", .{
        .root_source_file = b.path("groups/nax_bf16/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
        },
    });
    const nax_int8_mod = b.addModule("turbonax_nax_int8", .{
        .root_source_file = b.path("groups/nax_int8/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "hint8_format", .module = hint8_format_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
        },
    });
    const qsa_mod = b.addModule("turbonax_qsa", .{
        .root_source_file = b.path("groups/qsa/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_mod },
        },
    });
    const gdn_mod = b.addModule("turbonax_gdn", .{
        .root_source_file = b.path("groups/gdn/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_mod },
        },
    });
    const hc_mod = b.addModule("turbonax_hc", .{
        .root_source_file = b.path("groups/hc/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_mod },
        },
    });
    const dense_rf_rules_mod = b.createModule(.{
        .root_source_file = b.path("src/dense_rf_rules.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod }},
    });
    const dense_int8_mod = b.addModule("turbonax_dense_int8", .{
        .root_source_file = b.path("groups/dense_int8/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
            .{ .name = "dense_rf_rules", .module = dense_rf_rules_mod },
        },
    });
    const pack_mod = b.addModule("turbonax_pack", .{
        .root_source_file = b.path("groups/quant/src/pack/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const quant_mod = b.addModule("turbonax_quant", .{
        .root_source_file = b.path("groups/quant/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "turbonax_pack", .module = pack_mod },
            .{ .name = "hint8_format", .module = hint8_format_mod },
            .{ .name = "quant_decoder_hooks", .module = quant_decoder_hooks_mod },
            .{ .name = "sign_lut", .module = sign_lut_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
        },
    });
    const dflash2_mod = b.addModule("turbonax_dflash2", .{
        .root_source_file = b.path("groups/dflash2/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
        },
    });
    const gemm_gather_mod = b.addModule("turbonax_gemm_gather", .{
        .root_source_file = b.path("groups/gemm_gather/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
        },
    });
    const attn_mod = b.addModule("turbonax_attn", .{
        .root_source_file = b.path("groups/attn/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "fc_pipeline", .module = fc_pipeline_mod },
        },
    });

    // v2 host unit tests (fail-closed BM/N/K/dtype contracts + comptime ABI).
    const group_test_runner: ?std.Build.Step.Compile.TestRunner = if (v2_filters.len == 0)
        .{ .path = b.path("tools/strict_test_runner.zig"), .mode = .server }
    else
        null;
    const v2_step = b.step("v2-test", "Run PR 1 host tests, served-dispatch table check/self-test, and Metal 4.0 AIR lint");
    inline for (.{
        .{ "sign_lut", sign_lut_mod },
        .{ "fc_pipeline", fc_pipeline_mod },
        .{ "dense_rf_rules", dense_rf_rules_mod },
        .{ "hint8_format", hint8_format_mod },
        .{ "quant_decoder_hooks", quant_decoder_hooks_mod },
        .{ "w8a8_block_f64", w8a8_block_f64_mod },
        .{ "retrofit", retrofit_mod },
    }) |ref_entry| {
        const ref_t = b.addTest(.{
            .name = ref_entry[0],
            .root_module = ref_entry[1],
            .filters = v2_filters,
            .test_runner = group_test_runner,
        });
        const run_ref = b.addRunArtifact(ref_t);
        v2_step.dependOn(&run_ref.step);
        step.dependOn(&run_ref.step);
    }
    const nax_int8_unit_test = b.addTest(.{
        .name = "turbonax-nax-int8-test",
        .root_module = nax_int8_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_nax_int8_unit = b.addRunArtifact(nax_int8_unit_test);
    v2_step.dependOn(&run_nax_int8_unit.step);
    step.dependOn(&run_nax_int8_unit.step);

    const qsa_unit_test = b.addTest(.{
        .name = "turbonax-qsa-test",
        .root_module = qsa_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_qsa_unit = b.addRunArtifact(qsa_unit_test);
    v2_step.dependOn(&run_qsa_unit.step);
    step.dependOn(&run_qsa_unit.step);

    const gdn_unit_test = b.addTest(.{
        .name = "turbonax-gdn-test",
        .root_module = gdn_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_gdn_unit = b.addRunArtifact(gdn_unit_test);
    v2_step.dependOn(&run_gdn_unit.step);
    step.dependOn(&run_gdn_unit.step);

    const hc_unit_test = b.addTest(.{
        .name = "turbonax-hc-test",
        .root_module = hc_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_hc_unit = b.addRunArtifact(hc_unit_test);
    v2_step.dependOn(&run_hc_unit.step);
    step.dependOn(&run_hc_unit.step);
    const ple_ext_refusal_test = b.addTest(.{
        .name = "turbonax-ple-ext-refusal-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/ple_ext_refusal_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_hc", .module = hc_mod },
                .{ .name = "refusal_grid", .module = refusal_grid_mod },
                .{ .name = "v1_ple_refusal", .module = b.createModule(.{
                    .root_source_file = b.path("src/qwen4/ple_refusal.zig"),
                    .target = target,
                    .optimize = optimize,
                }) },
            },
        }),
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_ple_ext_refusal = b.addRunArtifact(ple_ext_refusal_test);
    v2_step.dependOn(&run_ple_ext_refusal.step);
    step.dependOn(&run_ple_ext_refusal.step);

    const quant_unit_test = b.addTest(.{
        .name = "turbonax-quant-test",
        .root_module = quant_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_quant_unit = b.addRunArtifact(quant_unit_test);
    v2_step.dependOn(&run_quant_unit.step);
    step.dependOn(&run_quant_unit.step);

    const pack_unit_test = b.addTest(.{
        .name = "turbonax-pack-test",
        .root_module = pack_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_pack_unit = b.addRunArtifact(pack_unit_test);
    run_pack_unit.setCwd(b.path("."));
    v2_step.dependOn(&run_pack_unit.step);
    step.dependOn(&run_pack_unit.step);

    const dense_int8_unit_test = b.addTest(.{
        .name = "turbonax-dense-int8-test",
        .root_module = dense_int8_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_dense_int8_unit = b.addRunArtifact(dense_int8_unit_test);
    v2_step.dependOn(&run_dense_int8_unit.step);
    step.dependOn(&run_dense_int8_unit.step);

    const dflash2_unit_test = b.addTest(.{
        .name = "turbonax-dflash2-test",
        .root_module = dflash2_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_dflash2_unit = b.addRunArtifact(dflash2_unit_test);
    v2_step.dependOn(&run_dflash2_unit.step);
    step.dependOn(&run_dflash2_unit.step);

    const nax_bf16_unit_test = b.addTest(.{
        .name = "turbonax-nax-bf16-test",
        .root_module = nax_bf16_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_nax_bf16_unit = b.addRunArtifact(nax_bf16_unit_test);
    v2_step.dependOn(&run_nax_bf16_unit.step);
    step.dependOn(&run_nax_bf16_unit.step);

    const gemm_gather_unit_test = b.addTest(.{
        .name = "turbonax-gemm-gather-test",
        .root_module = gemm_gather_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_gemm_gather_unit = b.addRunArtifact(gemm_gather_unit_test);
    v2_step.dependOn(&run_gemm_gather_unit.step);
    step.dependOn(&run_gemm_gather_unit.step);

    const gemm_gather_refusal_test = b.addTest(.{
        .name = "turbonax-gemm-gather-refusal-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("groups/gemm_gather/src/refusal_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_gemm_gather", .module = gemm_gather_mod },
                .{ .name = "refusal_grid", .module = refusal_grid_mod },
            },
        }),
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_gemm_gather_refusal = b.addRunArtifact(gemm_gather_refusal_test);
    v2_step.dependOn(&run_gemm_gather_refusal.step);
    step.dependOn(&run_gemm_gather_refusal.step);

    const quant_f3_refusal_test = b.addTest(.{
        .name = "turbonax-quant-f3-refusal-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/f3_quant_refusal_parity_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_quant", .module = quant_mod },
                .{ .name = "refusal_grid", .module = refusal_grid_mod },
                .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
                .{ .name = "v1_quant_refusal", .module = b.createModule(.{
                    .root_source_file = b.path("src/w8a8/quant_refusal.zig"),
                    .target = target,
                    .optimize = optimize,
                    .imports = &.{.{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod }},
                }) },
            },
        }),
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_quant_f3_refusal = b.addRunArtifact(quant_f3_refusal_test);
    v2_step.dependOn(&run_quant_f3_refusal.step);
    step.dependOn(&run_quant_f3_refusal.step);

    const attn_unit_test = b.addTest(.{
        .name = "turbonax-attn-test",
        .root_module = attn_mod,
        .filters = v2_filters,
        .test_runner = group_test_runner,
    });
    const run_attn_unit = b.addRunArtifact(attn_unit_test);
    v2_step.dependOn(&run_attn_unit.step);
    step.dependOn(&run_attn_unit.step);

    const run_refusal_grid_test = b.addRunArtifact(addStrictTest(b, .{
        .name = "turbonax-refusal-grid-test",
        .root_module = refusal_grid_mod,
    }));
    v2_step.dependOn(&run_refusal_grid_test.step);
    step.dependOn(&run_refusal_grid_test.step);

    const fc_pipeline_audit_test = addStrictTest(b, .{
        .name = "turbonax-fc-pipeline-audit-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/fc_pipeline_audit_test.zig"),
            .target = host_target,
            .optimize = optimize,
        }),
    });
    const run_fc_pipeline_audit_test = b.addRunArtifact(fc_pipeline_audit_test);
    run_fc_pipeline_audit_test.setCwd(b.path("."));
    addTrackedFileInputs(b, run_fc_pipeline_audit_test, groups_files, &.{".zig"});
    v2_step.dependOn(&run_fc_pipeline_audit_test.step);
    step.dependOn(&run_fc_pipeline_audit_test.step);

    const pkg_d_refusal_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/pkg_d_refusal_parity_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "refusal_grid", .module = refusal_grid_mod },
            .{ .name = "pkg_d_v1_refusal", .module = pkg_d_v1_refusal_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const run_pkg_d_refusal_parity = b.addRunArtifact(addStrictTest(b, .{
        .name = "turbonax-pkg-d-refusal-parity-test",
        .root_module = pkg_d_refusal_parity_mod,
        .filters = v2_filters,
    }));
    const pkg_d_refusal_parity_step = b.step("pkg-d-refusal-parity-test", "Run Package D host v1-vs-v2 refusal-parity grid tests");
    pkg_d_refusal_parity_step.dependOn(&run_pkg_d_refusal_parity.step);
    v2_step.dependOn(&run_pkg_d_refusal_parity.step);
    step.dependOn(&run_pkg_d_refusal_parity.step);

    // Pure-Zig BF16 MoE Decode v1-vs-v2 refusal-parity host test (frozen live v1 answers, `groups/common/refusal_grid.zig`).
    const bf16_moe_decode_refusal_test = addStrictTest(b, .{
        .name = "turbonax-bf16-moe-decode-refusal-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/bf16_moe_decode_refusal_test.zig"),
            .target = host_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "refusal_grid", .module = refusal_grid_mod },
                .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            },
        }),
    });
    const run_bf16_moe_decode_refusal = b.addRunArtifact(bf16_moe_decode_refusal_test);
    const bf16_moe_decode_refusal_step = b.step("bf16-moe-decode-refusal-test", "Run BF16 MoE decode v1-vs-v2 refusal parity host test");
    bf16_moe_decode_refusal_step.dependOn(&run_bf16_moe_decode_refusal.step);
    v2_step.dependOn(&run_bf16_moe_decode_refusal.step);
    step.dependOn(&run_bf16_moe_decode_refusal.step);
    const f5a_refusal_test = addStrictTest(b, .{
        .name = "turbonax-f5a-refusal-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/f5a_gemv_moe_refusal_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
                .{ .name = "refusal_grid", .module = refusal_grid_mod },
                .{ .name = "v1_f5a_refusal", .module = b.createModule(.{
                    .root_source_file = b.path("src/w8a8/f5a_refusal.zig"),
                    .target = target,
                    .optimize = optimize,
                    .imports = &.{.{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod }},
                }) },
            },
        }),
        .filters = v2_filters,
    });
    const run_f5a_refusal = b.addRunArtifact(f5a_refusal_test);
    v2_step.dependOn(&run_f5a_refusal.step);
    step.dependOn(&run_f5a_refusal.step);

    const f5b_refusal_test = addStrictTest(b, .{
        .name = "turbonax-f5b-refusal-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/f5b_lmhead_refusal_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
                .{ .name = "refusal_grid", .module = refusal_grid_mod },
                .{ .name = "v1_f5b_refusal", .module = b.createModule(.{
                    .root_source_file = b.path("src/w8a8/f5b_refusal.zig"),
                    .target = target,
                    .optimize = optimize,
                    .imports = &.{.{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod }},
                }) },
            },
        }),
        .filters = v2_filters,
    });
    const run_f5b_refusal = b.addRunArtifact(f5b_refusal_test);
    v2_step.dependOn(&run_f5b_refusal.step);
    step.dependOn(&run_f5b_refusal.step);

    const f4_rf_refusal_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/f4_rf_refusal_parity_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "refusal_grid", .module = refusal_grid_mod },
            .{ .name = "turbonax_dense_int8", .module = dense_int8_mod },
        },
    });
    const run_f4_rf_refusal_parity = b.addRunArtifact(addStrictTest(b, .{
        .name = "turbonax-f4-rf-refusal-parity-test",
        .root_module = f4_rf_refusal_parity_mod,
        .filters = v2_filters,
    }));
    const f4_rf_refusal_parity_step = b.step("f4-rf-refusal-parity-test", "Run F4-A dense_int8 RF host v1-vs-v2 refusal-parity grid tests");
    f4_rf_refusal_parity_step.dependOn(&run_f4_rf_refusal_parity.step);
    v2_step.dependOn(&run_f4_rf_refusal_parity.step);
    step.dependOn(&run_f4_rf_refusal_parity.step);

    // Generated served-dispatch table freshness + negative mutant self-test (wrong define & dropped row).
    const table_check_cmd = b.addSystemCommand(&.{
        "python3",
        "scripts/gen_served_dispatch_table.py",
        "--check",
        "--self-test",
    });
    table_check_cmd.setCwd(b.path("."));
    table_check_cmd.addFileInput(b.path("scripts/gen_served_dispatch_table.py"));
    table_check_cmd.addFileInput(b.path("tests/data/qwen4-served-dispatches-detail.tsv"));
    table_check_cmd.addFileInput(b.path("tests/data/qwen4-served-dispatches.tsv"));
    table_check_cmd.addFileInput(b.path("tests/generated_served_dispatch_table.zig"));
    addTrackedFileInputs(b, table_check_cmd, src_files, &.{ ".zig", ".metal" });
    addTrackedFileInputs(b, table_check_cmd, groups_files, &.{".zig"});
    v2_step.dependOn(&table_check_cmd.step);
    step.dependOn(&table_check_cmd.step);

    // Metal 4.0 AIR zero-overhead proof (m1 + m4), strict 0-alloca all-shader lint, and
    // shared `qs_nonfinite_lint` source gate over `groups/` kernel headers.
    const nonfinite_lint_host_mod = qs_host_dep.module("qs_nonfinite_lint");
    const air_check_exe = b.addExecutable(.{
        .name = "turbonax-air-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_air_check.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "qs_nonfinite_lint", .module = nonfinite_lint_host_mod },
            },
        }),
    });
    const air_check_test = addStrictTest(b, .{
        .name = "turbonax-air-check-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_air_check.zig"),
            .target = host_target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "qs_nonfinite_lint", .module = nonfinite_lint_host_mod },
            },
        }),
    });
    const run_air_check_test = b.addRunArtifact(air_check_test);
    v2_step.dependOn(&run_air_check_test.step);
    step.dependOn(&run_air_check_test.step);

    const run_air_check = b.addRunArtifact(air_check_exe);
    run_air_check.setName("turbonax-air-check");
    run_air_check.addArg("--groups-dir");
    run_air_check.addDirectoryArg(b.path("groups"));
    run_air_check.addDirectoryArg(gen_out_dir);
    _ = run_air_check.addOutputFileArg("turbonax_air_check.ok");
    addTrackedFileInputs(b, run_air_check, groups_files, &.{ ".qkh.hpp", ".qk.hpp", ".h", ".hpp", ".metal" });
    v2_step.dependOn(&run_air_check.step);
    step.dependOn(&run_air_check.step);

    const fetch = b.option(bool, "suite", "Fetch the pinned kit (build.zig.zon mlx_serve_kit) for the suite and GDN L16 gate steps") orelse false;
    const microbench_dir = b.option([]const u8, "microbench", "Path to external microbench core directory containing SHA-256 pinned core.zig, gputime.zig, pipeinfo_core.zig (required for GPU speed gates)");
    const mb_core_mod: *std.Build.Module = if (microbench_dir) |mb_dir| blk: {
        if (microbenchPinRefusal(b, mb_dir)) |why| {
            std.process.fatal("{s}", .{why});
        }
        const mod = b.createModule(.{
            .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ mb_dir, "core.zig" }) },
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        if (target.result.os.tag == .macos) {
            for ([_][]const u8{ "CoreFoundation", "Metal", "Foundation" }) |fw| mod.linkFramework(fw, .{});
        }
        break :blk mod;
    } else blk: {
        const mb_wf = b.addWriteFiles();
        const mb_stub = mb_wf.add("microbench_core_stub.zig",
            \\pub const available = false;
            \\
        );
        break :blk b.createModule(.{
            .root_source_file = mb_stub,
            .target = target,
            .optimize = optimize,
        });
    };
    const v1_kit_dir = b.option([]const u8, "v1-kit", "Optional local path to the pinned mlx_serve_kit directory for offline GDN L16 decode_replay gating (SHA-256 verified against kit digests.txt)");

    const pr1_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_served_dispatch_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_dense_int8", .module = dense_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
            .{ .name = "v1_w8a8_block_f64", .module = w8a8_block_f64_mod },
        },
    });
    pr1_gate_mod.addAnonymousImport("v1_hint8_gemv_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_gemv.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_hint8_moe_fused_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_moe_fused.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{
        .root_source_file = b.path("src/hint4l/moe.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_hint4l_lut_metal", .{
        .root_source_file = b.path("src/hint4l/lut.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_hint4l_moe_zig", .{
        .root_source_file = b.path("src/hint4l/moe.zig"),
    });
    pr1_gate_mod.addAnonymousImport("v1_qsa_metal", .{
        .root_source_file = b.path("src/attention/qsa.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_gdn_chunk_metal", .{
        .root_source_file = b.path("src/qwen4/gdn_chunk.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_epilogue_metal", .{
        .root_source_file = b.path("src/qwen4/epilogue.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_hc_metal", .{
        .root_source_file = b.path("src/qwen4/hc.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_ple_metal", .{
        .root_source_file = b.path("src/qwen4/ple.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_gemm_metal", .{
        .root_source_file = b.path("src/kernels/gemm.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_hint8_decode_narrow_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_decode_narrow.metal"),
    });
    const v1_kit_wf = b.addWriteFiles();
    var v1_decode_k1r_path: std.Build.LazyPath = v1_kit_wf.add("empty_decode_k1r.metal", "");
    var v1_log1p_path: std.Build.LazyPath = v1_kit_wf.add("empty_log1p.metal", "");
    var v1_router_fmt_path: std.Build.LazyPath = v1_kit_wf.add("empty_router.fmt.metal", "");
    var v1_router_gate_dot_path: std.Build.LazyPath = v1_kit_wf.add("empty_router_gate_dot.metal", "");
    var v1_router_softmax_sum_path: std.Build.LazyPath = v1_kit_wf.add("empty_router_softmax_sum.metal", "");
    var v1_router_gate_store_path: std.Build.LazyPath = v1_kit_wf.add("empty_router_gate_store.metal", "");
    var v1_qk_norm_rope_256_path: std.Build.LazyPath = v1_kit_wf.add("empty_qk_norm_rope_256.metal", "");
    var v1_kit_digests_path: std.Build.LazyPath = v1_kit_wf.add("empty_kit_digests.txt", "");
    var v1_fp4_scale_path: std.Build.LazyPath = v1_kit_wf.add("empty_fp4_scale.metal", "");
    var v1_steel_defines_path: std.Build.LazyPath = v1_kit_wf.add("empty_steel_defines.h", "");
    var v1_steel_type_traits_path: std.Build.LazyPath = v1_kit_wf.add("empty_steel_type_traits.h", "");
    var v1_steel_integral_constant_path: std.Build.LazyPath = v1_kit_wf.add("empty_steel_integral_constant.h", "");
    var v1_steel_nax_path: std.Build.LazyPath = v1_kit_wf.add("empty_steel_nax.h", "");
    if (v1_kit_dir) |dir| {
        v1_decode_k1r_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/gdn/decode_k1r.metal" }) };
        v1_log1p_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/gdn/log1p.metal" }) };
        v1_router_fmt_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/moe/router.fmt.metal" }) };
        v1_router_gate_dot_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/moe/router_gate_dot.metal" }) };
        v1_router_softmax_sum_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/moe/router_softmax_sum.metal" }) };
        v1_router_gate_store_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/moe/router_gate_store.metal" }) };
        v1_qk_norm_rope_256_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/rope/qk_norm_rope_256.metal" }) };
        v1_kit_digests_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/digests.txt" }) };
        v1_fp4_scale_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "src/kernels/common/fp4_scale.metal" }) };
        v1_steel_defines_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "lib/mlx-src/mlx/backend/metal/kernels/steel/defines.h" }) };
        v1_steel_type_traits_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "lib/mlx-src/mlx/backend/metal/kernels/steel/utils/type_traits.h" }) };
        v1_steel_integral_constant_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "lib/mlx-src/mlx/backend/metal/kernels/steel/utils/integral_constant.h" }) };
        v1_steel_nax_path = .{ .cwd_relative = b.pathJoin(&.{ dir, "lib/mlx-src/mlx/backend/metal/kernels/steel/gemm/nax.h" }) };
    } else if (fetch) {
        const kit = b.dependencyLazy("mlx_serve_kit", .{}) catch return;
        v1_decode_k1r_path = kit.path("src/kernels/gdn/decode_k1r.metal");
        v1_log1p_path = kit.path("src/kernels/gdn/log1p.metal");
        v1_router_fmt_path = kit.path("src/kernels/moe/router.fmt.metal");
        v1_router_gate_dot_path = kit.path("src/kernels/moe/router_gate_dot.metal");
        v1_router_softmax_sum_path = kit.path("src/kernels/moe/router_softmax_sum.metal");
        v1_router_gate_store_path = kit.path("src/kernels/moe/router_gate_store.metal");
        v1_qk_norm_rope_256_path = kit.path("src/kernels/rope/qk_norm_rope_256.metal");
        v1_kit_digests_path = kit.path("src/kernels/digests.txt");
        v1_fp4_scale_path = kit.path("src/kernels/common/fp4_scale.metal");
        v1_steel_defines_path = kit.path("lib/mlx-src/mlx/backend/metal/kernels/steel/defines.h");
        v1_steel_type_traits_path = kit.path("lib/mlx-src/mlx/backend/metal/kernels/steel/utils/type_traits.h");
        v1_steel_integral_constant_path = kit.path("lib/mlx-src/mlx/backend/metal/kernels/steel/utils/integral_constant.h");
        v1_steel_nax_path = kit.path("lib/mlx-src/mlx/backend/metal/kernels/steel/gemm/nax.h");
    }
    pr1_gate_mod.addAnonymousImport("v1_mpp_metal", .{
        .root_source_file = b.path("groups/common/mpp.metal"),
    });
    pr1_gate_mod.addAnonymousImport("v1_decode_k1r_metal", .{
        .root_source_file = v1_decode_k1r_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_log1p_metal", .{
        .root_source_file = v1_log1p_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_router_fmt_metal", .{
        .root_source_file = v1_router_fmt_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_router_gate_dot_metal", .{
        .root_source_file = v1_router_gate_dot_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_router_softmax_sum_metal", .{
        .root_source_file = v1_router_softmax_sum_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_router_gate_store_metal", .{
        .root_source_file = v1_router_gate_store_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_qk_norm_rope_256_metal", .{
        .root_source_file = v1_qk_norm_rope_256_path,
    });
    pr1_gate_mod.addAnonymousImport("v1_kit_digests_txt", .{
        .root_source_file = v1_kit_digests_path,
    });

    // Shared GPU gate harness host unit tests (mutant runner, guarded sentinels, branch tracker, standard speed gate interface).
    const gate_harness_test = addStrictTest(b, .{
        .name = "turbonax-gate-harness-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_gate_harness.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickmlx", .module = qmlx_mod },
                .{ .name = "microbench_core", .module = mb_core_mod },
            },
        }),
        .filters = &.{"host:"},
    });
    const run_gate_harness_test = b.addRunArtifact(gate_harness_test);
    const gate_harness_step = b.step("gate-harness-test", "Run shared GPU gate harness host unit tests");
    gate_harness_step.dependOn(&run_gate_harness_test.step);
    v2_step.dependOn(&run_gate_harness_test.step);
    step.dependOn(&run_gate_harness_test.step);

    // Host-only invariant test inside gpu_served_dispatch_gate.zig
    const pr1_host_test = addStrictTest(b, .{
        .name = "turbonax-pr1-table-host-test",
        .root_module = pr1_gate_mod,
        .filters = &.{"host:"},
    });
    const run_pr1_host = b.addRunArtifact(pr1_host_test);
    v2_step.dependOn(&run_pr1_host.step);
    step.dependOn(&run_pr1_host.step);

    const pr1_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-pr1-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-parity:"},
    });
    const pr1_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-pr1-served-gate",
        .root_module = pr1_gate_mod,
        .filters = if (v2_filters.len > 0) v2_filters else &.{"gpu-abba:"},
    });
    const gpu_pr1_compile_step = b.step("gpu-pr1-compile", "Compile PR 1 per-row served-dispatch GPU parity and A/B/B/A gate");
    gpu_pr1_compile_step.dependOn(&b.addInstallArtifact(pr1_gpu_parity_test, .{}).step);
    gpu_pr1_compile_step.dependOn(&pr1_gpu_abba_test.step);

    const gpu_pr1_parity_step = b.step("gpu-pr1-parity", "Run PR 1 per-row served-dispatch GPU 0-ULP parity + f64 oracle (correctness only, no timing)");
    const run_pr1_parity = b.addRunArtifact(pr1_gpu_parity_test);
    run_pr1_parity.has_side_effects = true;
    gpu_pr1_parity_step.dependOn(&run_pr1_parity.step);

    const gpu_pr1_gate_step = b.step("gpu-pr1-gate", "Run PR 1 per-row served-dispatch GPU gate (0-ULP + count-weighted A/B/B/A + f64 oracle)");
    const run_pr1_gpu = b.addRunArtifact(pr1_gpu_abba_test);
    run_pr1_gpu.has_side_effects = true;
    gpu_pr1_gate_step.dependOn(&run_pr1_gpu.step);

    const router_sort_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-router-sort-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-router-sort-parity:"},
    });
    const gpu_router_sort_compile_step = b.step("gpu-router-sort-compile", "Compile PR 7 decode router/sort GPU parity gate");
    gpu_router_sort_compile_step.dependOn(&b.addInstallArtifact(router_sort_gpu_parity_test, .{}).step);
    const gpu_router_sort_parity_step = b.step("gpu-router-sort-parity", "Run PR 7 decode router/sort GPU 0-ULP parity + stock ties + CPU oracle + GPU mutants (no timing)");
    const run_router_sort_parity = b.addRunArtifact(router_sort_gpu_parity_test);
    run_router_sort_parity.has_side_effects = true;
    gpu_router_sort_parity_step.dependOn(&run_router_sort_parity.step);

    const prefill_router_sort_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-prefill-router-sort-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-prefill-router-sort-parity:"},
    });
    const gpu_prefill_router_sort_compile_step = b.step("gpu-prefill-router-sort-compile", "Compile PR 8 prefill router/sort GPU parity gate");
    gpu_prefill_router_sort_compile_step.dependOn(&b.addInstallArtifact(prefill_router_sort_gpu_parity_test, .{}).step);
    const gpu_prefill_router_sort_parity_step = b.step("gpu-prefill-router-sort-parity", "Run PR 8 prefill router/sort GPU 0-ULP parity + CPU oracles + GPU mutants (no timing)");
    const run_prefill_router_sort_parity = b.addRunArtifact(prefill_router_sort_gpu_parity_test);
    run_prefill_router_sort_parity.has_side_effects = true;
    gpu_prefill_router_sort_parity_step.dependOn(&run_prefill_router_sort_parity.step);

    const gdn_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-gdn-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-gdn-parity:"},
    });
    const gdn_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-gdn-served-gate",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-gdn-abba:"},
    });
    const gpu_gdn_compile_step = b.step("gpu-gdn-compile", "Compile GDN per-row served-dispatch GPU parity and A/B/B/A gate");
    gpu_gdn_compile_step.dependOn(&b.addInstallArtifact(gdn_gpu_parity_test, .{}).step);
    gpu_gdn_compile_step.dependOn(&gdn_gpu_abba_test.step);

    const gpu_gdn_parity_step = b.step("gpu-gdn-parity", "Run GDN served-dispatch GPU 0-ULP parity + f64 oracles + GPU mutants (correctness only, no timing)");
    const run_gdn_parity = b.addRunArtifact(gdn_gpu_parity_test);
    run_gdn_parity.has_side_effects = true;
    gpu_gdn_parity_step.dependOn(&run_gdn_parity.step);

    const gpu_gdn_gate_step = b.step("gpu-gdn-gate", "Run GDN served-dispatch GPU gate (0-ULP + count-weighted A/B/B/A + f64 oracles + GPU mutants)");
    const run_gdn_gpu = b.addRunArtifact(gdn_gpu_abba_test);
    run_gdn_gpu.has_side_effects = true;
    gpu_gdn_gate_step.dependOn(&run_gdn_gpu.step);

    const qsa_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-qsa-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-qsa-parity:"},
    });
    const qsa_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-qsa-served-gate",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-qsa-abba:"},
    });
    const gpu_qsa_compile_step = b.step("gpu-qsa-compile", "Compile QSA 15-row served-dispatch GPU parity and A/B/B/A gate");
    gpu_qsa_compile_step.dependOn(&b.addInstallArtifact(qsa_gpu_parity_test, .{}).step);
    gpu_qsa_compile_step.dependOn(&qsa_gpu_abba_test.step);

    const gpu_qsa_parity_step = b.step("gpu-qsa-parity", "Run QSA 15-row served-dispatch GPU 0-ULP parity + f64 oracles + 9 GPU mutants (correctness only, no timing)");
    const run_qsa_parity = b.addRunArtifact(qsa_gpu_parity_test);
    run_qsa_parity.has_side_effects = true;
    gpu_qsa_parity_step.dependOn(&run_qsa_parity.step);

    const gpu_qsa_gate_step = b.step("gpu-qsa-gate", "Run QSA 15-row served-dispatch GPU gate (0-ULP + count-weighted A/B/B/A + f64 oracles + 9 GPU mutants)");
    const run_qsa_gpu = b.addRunArtifact(qsa_gpu_abba_test);
    run_qsa_gpu.has_side_effects = true;
    gpu_qsa_gate_step.dependOn(&run_qsa_gpu.step);

    const hc_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-hc-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-hc-parity:"},
    });
    const hc_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-hc-served-gate",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-hc-abba:"},
    });
    const gpu_hc_compile_step = b.step("gpu-hc-compile", "Compile HC per-row served-dispatch GPU parity and A/B/B/A gate");
    gpu_hc_compile_step.dependOn(&hc_gpu_parity_test.step);
    gpu_hc_compile_step.dependOn(&hc_gpu_abba_test.step);

    const gpu_hc_parity_step = b.step("gpu-hc-parity", "Run HC 29-row served-dispatch GPU 0-ULP parity + f64 oracle + GPU mutants (correctness only, no timing)");
    const run_hc_parity = b.addRunArtifact(hc_gpu_parity_test);
    run_hc_parity.has_side_effects = true;
    gpu_hc_parity_step.dependOn(&run_hc_parity.step);

    const gpu_hc_gate_step = b.step("gpu-hc-gate", "Run HC 29-row served-dispatch GPU gate (0-ULP + count-weighted A/B/B/A + f64 oracle + GPU mutants)");
    const run_hc_gpu = b.addRunArtifact(hc_gpu_abba_test);
    run_hc_gpu.has_side_effects = true;
    gpu_hc_gate_step.dependOn(&run_hc_gpu.step);

    const hc_affine_q8g64_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_hc_affine_q8g64_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
        },
    });
    const hc_affine_q8g64_parity_test = addStrictTest(b, .{
        .name = "turbonax-hc-affine-q8g64-parity",
        .root_module = hc_affine_q8g64_gate_mod,
        .filters = &.{"gpu-hc-affine-q8g64-parity:"},
    });
    const hc_affine_q8g64_gate_test = addStrictTest(b, .{
        .name = "turbonax-hc-affine-q8g64-gate",
        .root_module = hc_affine_q8g64_gate_mod,
        .filters = &.{"gpu-hc-affine-q8g64-speed:"},
    });
    const gpu_hc_affine_q8g64_compile_step = b.step("gpu-hc-affine-q8g64-compile", "Compile affine Q8-G64 2-launch HC parity and speed gates");
    gpu_hc_affine_q8g64_compile_step.dependOn(&hc_affine_q8g64_parity_test.step);
    gpu_hc_affine_q8g64_compile_step.dependOn(&hc_affine_q8g64_gate_test.step);

    const gpu_hc_affine_q8g64_parity_step = b.step("gpu-hc-affine-q8g64-parity", "Run affine Q8-G64 2-launch HC Stock MLX 0.33.0 0-ULP parity (no timing)");
    const run_hc_affine_q8g64_parity = b.addRunArtifact(hc_affine_q8g64_parity_test);
    run_hc_affine_q8g64_parity.has_side_effects = true;
    gpu_hc_affine_q8g64_parity_step.dependOn(&run_hc_affine_q8g64_parity.step);

    const gpu_hc_affine_q8g64_gate_step = b.step("gpu-hc-affine-q8g64-gate", "Run affine Q8-G64 2-launch HC standard speed gate");
    const run_hc_affine_q8g64_gate = b.addRunArtifact(hc_affine_q8g64_gate_test);
    run_hc_affine_q8g64_gate.has_side_effects = true;
    gpu_hc_affine_q8g64_gate_step.dependOn(&run_hc_affine_q8g64_gate.step);

    const hc_unified_parity_test = addStrictTest(b, .{
        .name = "turbonax-hc-unified-parity-gate",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_hc_unified_parity_gate.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "turbonax_hc", .module = hc_mod },
                .{ .name = "sign_lut", .module = sign_lut_mod },
                .{ .name = "turbonax_quant", .module = quant_mod },
                .{ .name = "microbench_core", .module = mb_core_mod },
            },
        }),
    });
    const gpu_hc_unified_parity_compile_step = b.step("gpu-hc-unified-compile", "Compile Unified HC (HINT8/HINT4L/oQ4e, BM=1..8) 0-ULP parity gate without touching GPU");
    gpu_hc_unified_parity_compile_step.dependOn(&b.addInstallArtifact(hc_unified_parity_test, .{}).step);

    const gpu_hc_unified_parity_step = b.step("gpu-hc-unified-parity", "Run Unified HC (HINT8/HINT4L/oQ4e, BM=1..8) 0-ULP parity and row-invariance GPU gate");
    const run_hc_unified_parity = b.addRunArtifact(hc_unified_parity_test);
    run_hc_unified_parity.has_side_effects = true;
    gpu_hc_unified_parity_step.dependOn(&run_hc_unified_parity.step);

    const hc_affine_prefill_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_hc_affine_prefill_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
        },
    });
    const hc_affine_prefill_parity_test = addStrictTest(b, .{
        .name = "turbonax-hc-affine-prefill-parity",
        .root_module = hc_affine_prefill_gate_mod,
        .filters = &.{"gpu-hc-affine-prefill-parity:"},
    });
    const hc_affine_prefill_gate_test = addStrictTest(b, .{
        .name = "turbonax-hc-affine-prefill-gate",
        .root_module = hc_affine_prefill_gate_mod,
        .filters = &.{"gpu-hc-affine-prefill-speed:"},
    });
    const gpu_hc_affine_prefill_compile_step = b.step("gpu-hc-affine-prefill-compile", "Compile affine Q8-G64 prefill HC parity and speed gates");
    gpu_hc_affine_prefill_compile_step.dependOn(&hc_affine_prefill_parity_test.step);
    gpu_hc_affine_prefill_compile_step.dependOn(&hc_affine_prefill_gate_test.step);

    const gpu_hc_affine_prefill_parity_step = b.step("gpu-hc-affine-prefill-parity", "Run affine Q8-G64 prefill HC 0-ULP parity and live shader mutants (no timing)");
    const run_hc_affine_prefill_parity = b.addRunArtifact(hc_affine_prefill_parity_test);
    run_hc_affine_prefill_parity.has_side_effects = true;
    gpu_hc_affine_prefill_parity_step.dependOn(&run_hc_affine_prefill_parity.step);

    const gpu_hc_affine_prefill_gate_step = b.step("gpu-hc-affine-prefill-gate", "Run affine Q8-G64 prefill HC standard speed gate");
    const run_hc_affine_prefill_gate = b.addRunArtifact(hc_affine_prefill_gate_test);
    run_hc_affine_prefill_gate.has_side_effects = true;
    gpu_hc_affine_prefill_gate_step.dependOn(&run_hc_affine_prefill_gate.step);

    const nax_bf16_moe_prefill_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_nax_bf16_moe_prefill_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        },
    });
    const nax_bf16_moe_prefill_parity_test = addStrictTest(b, .{
        .name = "turbonax-nax-bf16-moe-prefill-parity",
        .root_module = nax_bf16_moe_prefill_gate_mod,
        .filters = &.{"gpu-nax-bf16-moe-prefill-parity:"},
    });
    const nax_bf16_moe_prefill_gate_test = addStrictTest(b, .{
        .name = "turbonax-nax-bf16-moe-prefill-gate",
        .root_module = nax_bf16_moe_prefill_gate_mod,
        .filters = &.{"gpu-nax-bf16-moe-prefill-speed:"},
    });
    const gpu_nax_bf16_moe_prefill_compile_step = b.step("gpu-nax-bf16-moe-prefill-compile", "Compile compact active-tile Q4-G64 MoE prefill parity and speed gates");
    gpu_nax_bf16_moe_prefill_compile_step.dependOn(&nax_bf16_moe_prefill_parity_test.step);
    gpu_nax_bf16_moe_prefill_compile_step.dependOn(&nax_bf16_moe_prefill_gate_test.step);

    const gpu_nax_bf16_moe_prefill_parity_step = b.step("gpu-nax-bf16-moe-prefill-parity", "Run compact active-tile Q4-G64 MoE prefill parity, determinism, and mutants (no timing)");
    const run_nax_bf16_moe_prefill_parity = b.addRunArtifact(nax_bf16_moe_prefill_parity_test);
    run_nax_bf16_moe_prefill_parity.has_side_effects = true;
    gpu_nax_bf16_moe_prefill_parity_step.dependOn(&run_nax_bf16_moe_prefill_parity.step);

    const gpu_nax_bf16_moe_prefill_gate_step = b.step("gpu-nax-bf16-moe-prefill-gate", "Run compact active-tile Q4-G64 MoE prefill standard speed gate");
    const run_nax_bf16_moe_prefill_gate = b.addRunArtifact(nax_bf16_moe_prefill_gate_test);
    run_nax_bf16_moe_prefill_gate.has_side_effects = true;
    gpu_nax_bf16_moe_prefill_gate_step.dependOn(&run_nax_bf16_moe_prefill_gate.step);
    const ple_ext_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_ple_ext_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    ple_ext_gate_mod.addAnonymousImport("v1_ple_metal", .{ .root_source_file = b.path("src/qwen4/ple.metal") });
    const ple_ext_parity_test = addStrictTest(b, .{
        .name = "turbonax-ple-ext-parity",
        .root_module = ple_ext_gate_mod,
        .filters = &.{"gpu-ple-ext-parity:"},
    });
    const ple_ext_abba_test = addStrictTest(b, .{
        .name = "turbonax-ple-ext-gate",
        .root_module = ple_ext_gate_mod,
        .filters = &.{"gpu-ple-ext-abba:"},
    });
    const gpu_ple_ext_compile_step = b.step("gpu-ple-ext-compile", "Compile extended PLE (12 shipped-caller graphs) GPU parity and speed gates");
    gpu_ple_ext_compile_step.dependOn(&b.addInstallArtifact(ple_ext_parity_test, .{}).step);
    gpu_ple_ext_compile_step.dependOn(&b.addInstallArtifact(ple_ext_abba_test, .{}).step);

    const gpu_ple_ext_parity_step = b.step("gpu-ple-ext-parity", "Run extended PLE 12-graph 0-ULP parity + ROW_MAP + 2 kernel mutants");
    const run_ple_ext_parity = b.addRunArtifact(ple_ext_parity_test);
    run_ple_ext_parity.has_side_effects = true;
    gpu_ple_ext_parity_step.dependOn(&run_ple_ext_parity.step);

    const pr13_attn_ple_parity_test = addStrictTest(b, .{
        .name = "turbonax-pr13-attn-ple-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-pr13-attn-ple-parity:"},
    });
    const gpu_pr13_attn_ple_compile_step = b.step("gpu-pr13-attn-ple-compile", "Compile served PR13 qk_norm_rope_256 (3 rows) + PLE Layer-2 (5 rows) GPU parity");
    gpu_pr13_attn_ple_compile_step.dependOn(&b.addInstallArtifact(pr13_attn_ple_parity_test, .{}).step);

    const gpu_pr13_attn_ple_parity_step = b.step("gpu-pr13-attn-ple-parity", "Run served PR13 qk_norm_rope_256 (3 rows) + PLE Layer-2 (5 rows) GPU parity");
    const run_pr13_attn_ple_parity = b.addRunArtifact(pr13_attn_ple_parity_test);
    run_pr13_attn_ple_parity.has_side_effects = true;
    gpu_pr13_attn_ple_parity_step.dependOn(&run_pr13_attn_ple_parity.step);

    const gpu_ple_ext_gate_step = b.step("gpu-ple-ext-gate", "Run extended PLE 5-row standard microbench speed gate vs verbatim v1");
    const run_ple_ext_abba = b.addRunArtifact(ple_ext_abba_test);
    run_ple_ext_abba.has_side_effects = true;
    gpu_ple_ext_gate_step.dependOn(&run_ple_ext_abba.step);

    const quant_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_quant_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_quant", .module = quant_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
            .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
        },
    });
    quant_gate_mod.addAnonymousImport("v1_hint8_gemv_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_gemv.metal"),
    });
    quant_gate_mod.addAnonymousImport("v1_w8a8_quant_metal", .{
        .root_source_file = b.path("src/w8a8/w8a8_quant.metal"),
    });
    quant_gate_mod.addAnonymousImport("v1_hint8_nax_narrow_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_nax_narrow.metal"),
    });
    quant_gate_mod.addAnonymousImport("v1_hint8_moe_fused_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_moe_fused.metal"),
    });
    quant_gate_mod.addAnonymousImport("v1_mpp_metal", .{
        .root_source_file = b.path("groups/common/mpp.metal"),
    });

    const quant_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-quant-served-parity",
        .root_module = quant_gate_mod,
        .filters = &.{"gpu-quant-parity:"},
    });
    const quant_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-quant-served-gate",
        .root_module = quant_gate_mod,
        .filters = if (v2_filters.len > 0) v2_filters else &.{"gpu-quant-abba:"},
    });
    const gpu_quant_compile_step = b.step("gpu-quant-compile", "Compile quant/rot per-row served-dispatch GPU parity and A/B/B/A gate");
    gpu_quant_compile_step.dependOn(&quant_gpu_parity_test.step);
    gpu_quant_compile_step.dependOn(&quant_gpu_abba_test.step);

    const gpu_quant_parity_step = b.step("gpu-quant-parity", "Run quant/rot per-row served-dispatch GPU 0-ULP parity + f64 oracle + GPU mutants");
    const run_quant_parity = b.addRunArtifact(quant_gpu_parity_test);
    run_quant_parity.has_side_effects = true;
    gpu_quant_parity_step.dependOn(&run_quant_parity.step);

    const gpu_quant_gate_step = b.step("gpu-quant-gate", "Run quant/rot per-row served-dispatch GPU gate (0-ULP + count-weighted A/B/B/A + f64 oracle + GPU mutants)");
    const run_quant_gpu = b.addRunArtifact(quant_gpu_abba_test);
    run_quant_gpu.has_side_effects = true;
    gpu_quant_gate_step.dependOn(&run_quant_gpu.step);

    // Option-B F3 quant/rot GPU parity, mutant, and caller-shape speed gate
    const f3_quant_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_f3_quant_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_quant", .module = quant_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
        },
    });
    f3_quant_gate_mod.addAnonymousImport("v1_w8a8_quant_metal", .{ .root_source_file = b.path("src/w8a8/w8a8_quant.metal") });
    f3_quant_gate_mod.addAnonymousImport("v1_hint8_nax_narrow_metal", .{ .root_source_file = b.path("src/w8a8/hint8_nax_narrow.metal") });
    f3_quant_gate_mod.addAnonymousImport("v1_hint8_gemv_metal", .{ .root_source_file = b.path("src/w8a8/hint8_gemv.metal") });
    f3_quant_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });

    const f3_quant_parity_test = addStrictTest(b, .{
        .name = "turbonax-f3-quant-parity",
        .root_module = f3_quant_gate_mod,
        .filters = &.{"gpu-f3-quant-parity:"},
    });
    const f3_quant_speed_test = addStrictTest(b, .{
        .name = "turbonax-f3-quant-speed",
        .root_module = f3_quant_gate_mod,
        .filters = if (v2_filters.len > 0) v2_filters else &.{"gpu-f3-quant-speed:"},
    });
    const gpu_f3_quant_compile_step = b.step("gpu-f3-quant-compile", "Compile F3 Option-B quant/rot GPU parity and speed gate");
    gpu_f3_quant_compile_step.dependOn(&b.addInstallArtifact(f3_quant_parity_test, .{}).step);
    gpu_f3_quant_compile_step.dependOn(&f3_quant_speed_test.step);

    const gpu_f3_quant_parity_step = b.step("gpu-f3-quant-parity", "Run F3 Option-B quant/rot 29-graph 0-ULP GPU parity + f64 oracle + GPU mutants");
    const run_f3_quant_parity = b.addRunArtifact(f3_quant_parity_test);
    run_f3_quant_parity.has_side_effects = true;
    gpu_f3_quant_parity_step.dependOn(&run_f3_quant_parity.step);

    const gpu_f3_quant_gate_step = b.step("gpu-f3-quant-gate", "Run F3 Option-B quant/rot caller-shape M5 Ultra speed gate");
    const run_f3_quant_speed = b.addRunArtifact(f3_quant_speed_test);
    run_f3_quant_speed.has_side_effects = true;
    gpu_f3_quant_gate_step.dependOn(&run_f3_quant_speed.step);

    // Retrofit HINT8 converters GPU parity, mutant, and paired A/B/B/A speed gate
    const hint8_convert_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_hint8_convert_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_quant", .module = quant_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
            .{ .name = "retrofit", .module = retrofit_mod },
        },
    });

    const hint8_convert_parity_test = addStrictTest(b, .{
        .name = "turbonax-hint8-convert-parity",
        .root_module = hint8_convert_gate_mod,
        .filters = &.{"gpu-hint8-convert-parity:"},
    });
    const hint8_convert_abba_test = addStrictTest(b, .{
        .name = "turbonax-hint8-convert-gate",
        .root_module = hint8_convert_gate_mod,
        .filters = &.{"gpu-hint8-convert-abba:"},
    });

    const install_hint8_convert_parity = b.addInstallArtifact(hint8_convert_parity_test, .{});
    const gpu_hint8_convert_compile_step = b.step("gpu-hint8-convert-compile", "Compile retrofit HINT8 converter GPU parity and A/B/B/A gate");
    gpu_hint8_convert_compile_step.dependOn(&install_hint8_convert_parity.step);
    gpu_hint8_convert_compile_step.dependOn(&hint8_convert_abba_test.step);

    const gpu_hint8_convert_parity_step = b.step("gpu-hint8-convert-parity", "Run retrofit HINT8 converter GPU 0-ULP parity + oracle + 9 GPU mutants (no timing)");
    const run_hint8_convert_parity = b.addRunArtifact(hint8_convert_parity_test);
    run_hint8_convert_parity.has_side_effects = true;
    gpu_hint8_convert_parity_step.dependOn(&run_hint8_convert_parity.step);

    const gpu_hint8_convert_gate_step = b.step("gpu-hint8-convert-gate", "Run retrofit HINT8 converter GPU gate (0-ULP + paired A/B/B/A vs v1)");
    const run_hint8_convert_gpu = b.addRunArtifact(hint8_convert_abba_test);
    run_hint8_convert_gpu.has_side_effects = true;
    gpu_hint8_convert_gate_step.dependOn(&run_hint8_convert_gpu.step);

    const dense_int8_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-dense-int8-served-parity",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-dense-int8-parity:"},
    });
    const dense_int8_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-dense-int8-served-gate",
        .root_module = pr1_gate_mod,
        .filters = &.{"gpu-dense-int8-abba:"},
    });
    const gpu_dense_int8_compile_step = b.step("gpu-dense-int8-compile", "Compile dense_int8 per-row served-dispatch GPU parity and A/B/B/A gate");
    gpu_dense_int8_compile_step.dependOn(&dense_int8_gpu_parity_test.step);
    gpu_dense_int8_compile_step.dependOn(&dense_int8_gpu_abba_test.step);

    const gpu_dense_int8_parity_step = b.step("gpu-dense-int8-parity", "Run dense_int8 17-row served-dispatch GPU 0-ULP parity + oracle + GPU mutants (correctness only, no timing)");
    const run_dense_int8_parity = b.addRunArtifact(dense_int8_gpu_parity_test);
    run_dense_int8_parity.has_side_effects = true;
    gpu_dense_int8_parity_step.dependOn(&run_dense_int8_parity.step);

    const gpu_dense_int8_gate_step = b.step("gpu-dense-int8-gate", "Run dense_int8 17-row served-dispatch GPU gate (0-ULP + count-weighted A/B/B/A + oracle + GPU mutants)");
    const run_dense_int8_gpu = b.addRunArtifact(dense_int8_gpu_abba_test);
    run_dense_int8_gpu.has_side_effects = true;
    gpu_dense_int8_gate_step.dependOn(&run_dense_int8_gpu.step);

    const f4_rf_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_f4_rf_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_dense_int8", .module = dense_int8_mod },
            .{ .name = "microbench_core", .module = mb_core_mod },
        },
    });
    f4_rf_gate_mod.addAnonymousImport("v1_gemm_metal", .{
        .root_source_file = b.path("src/kernels/gemm.metal"),
    });
    f4_rf_gate_mod.addAnonymousImport("v1_mpp_metal", .{
        .root_source_file = b.path("groups/common/mpp.metal"),
    });
    const f4_rf_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-f4-rf-parity",
        .root_module = f4_rf_gate_mod,
        .filters = &.{"gpu-f4-rf-parity:"},
    });
    const f4_rf_gpu_abba_test = addStrictTest(b, .{
        .name = "turbonax-f4-rf-abba",
        .root_module = f4_rf_gate_mod,
        .filters = &.{"gpu-f4-rf-abba:"},
    });
    const install_f4_rf_parity = b.addInstallArtifact(f4_rf_gpu_parity_test, .{});
    const install_f4_rf_abba = b.addInstallArtifact(f4_rf_gpu_abba_test, .{});
    const gpu_f4_rf_compile_step = b.step("gpu-f4-rf-compile", "Compile F4-A dense_int8 RF GPU parity and A/B/B/A gate");
    gpu_f4_rf_compile_step.dependOn(&install_f4_rf_parity.step);
    gpu_f4_rf_compile_step.dependOn(&install_f4_rf_abba.step);

    const gpu_f4_rf_parity_step = b.step("gpu-f4-rf-parity", "Run F4-A dense_int8 RF 30-graph GPU 0-ULP parity + code mutants (no timing)");
    const run_f4_rf_parity = b.addRunArtifact(f4_rf_gpu_parity_test);
    run_f4_rf_parity.has_side_effects = true;
    gpu_f4_rf_parity_step.dependOn(&run_f4_rf_parity.step);

    const gpu_f4_rf_gate_step = b.step("gpu-f4-rf-gate", "Run F4-A dense_int8 RF real-caller paired A/B/B/A speed gate");
    const run_f4_rf_abba = b.addRunArtifact(f4_rf_gpu_abba_test);
    run_f4_rf_abba.has_side_effects = true;
    gpu_f4_rf_gate_step.dependOn(&run_f4_rf_abba.step);

    const narrow_rf_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_narrow_rf_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_dense_int8", .module = dense_int8_mod },
            .{ .name = "microbench_core", .module = mb_core_mod },
        },
    });
    narrow_rf_gate_mod.addAnonymousImport("v1_hint8_nax_narrow_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_nax_narrow.metal"),
    });
    narrow_rf_gate_mod.addAnonymousImport("v1_mpp_metal", .{
        .root_source_file = b.path("groups/common/mpp.metal"),
    });
    const narrow_rf_gpu_parity_test = addStrictTest(b, .{
        .name = "turbonax-narrow-rf-parity",
        .root_module = narrow_rf_gate_mod,
        .filters = &.{"gpu-narrow-rf-parity:"},
    });
    const narrow_rf_gpu_paired_test = addStrictTest(b, .{
        .name = "turbonax-narrow-rf-paired",
        .root_module = narrow_rf_gate_mod,
        .filters = &.{"gpu-narrow-rf-paired:"},
    });
    const install_narrow_rf_parity = b.addInstallArtifact(narrow_rf_gpu_parity_test, .{});
    const install_narrow_rf_paired = b.addInstallArtifact(narrow_rf_gpu_paired_test, .{});
    const gpu_narrow_rf_compile_step = b.step("gpu-narrow-rf-compile", "Compile dense_int8 narrow RF GPU parity and PairedGate");
    gpu_narrow_rf_compile_step.dependOn(&install_narrow_rf_parity.step);
    gpu_narrow_rf_compile_step.dependOn(&install_narrow_rf_paired.step);

    const gpu_narrow_rf_parity_step = b.step("gpu-narrow-rf-parity", "Run dense_int8 narrow RF 2-graph GPU 0-ULP parity + oracle + 3 GPU mutants (no timing)");
    const run_narrow_rf_parity = b.addRunArtifact(narrow_rf_gpu_parity_test);
    run_narrow_rf_parity.has_side_effects = true;
    gpu_narrow_rf_parity_step.dependOn(&run_narrow_rf_parity.step);

    const gpu_narrow_rf_gate_step = b.step("gpu-narrow-rf-gate", "Run dense_int8 narrow RF Inkling 2 PairedGate speed gate (invoke via paired.py)");
    const run_narrow_rf_paired = b.addRunArtifact(narrow_rf_gpu_paired_test);
    run_narrow_rf_paired.has_side_effects = true;
    gpu_narrow_rf_gate_step.dependOn(&run_narrow_rf_paired.step);

    const bf16_lmhead_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_bf16_lmhead_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    bf16_lmhead_gate_mod.addAnonymousImport("v1_hint8_gemv_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_gemv.metal"),
    });

    const bf16_lmhead_parity_test = addStrictTest(b, .{
        .name = "turbonax-bf16-lmhead-parity",
        .root_module = bf16_lmhead_gate_mod,
        .filters = &.{"gpu-bf16-lmhead-parity:"},
    });
    const bf16_lmhead_abba_test = addStrictTest(b, .{
        .name = "turbonax-bf16-lmhead-gate",
        .root_module = bf16_lmhead_gate_mod,
        .filters = &.{"gpu-bf16-lmhead-abba:"},
    });
    const gpu_bf16_lmhead_compile_step = b.step("gpu-bf16-lmhead-compile", "Compile BF16 dense NT + LM-head GEMV GPU parity and A/B/B/A gate");
    gpu_bf16_lmhead_compile_step.dependOn(&bf16_lmhead_parity_test.step);
    gpu_bf16_lmhead_compile_step.dependOn(&bf16_lmhead_abba_test.step);

    const gpu_bf16_lmhead_parity_step = b.step("gpu-bf16-lmhead-parity", "Run BF16 dense NT + 13-row LM-head GEMV GPU 0-ULP parity + f64 oracles + GPU mutants");
    const run_bf16_lmhead_parity = b.addRunArtifact(bf16_lmhead_parity_test);
    run_bf16_lmhead_parity.has_side_effects = true;
    gpu_bf16_lmhead_parity_step.dependOn(&run_bf16_lmhead_parity.step);

    const gpu_bf16_lmhead_gate_step = b.step("gpu-bf16-lmhead-gate", "Run BF16 dense NT + 13-row LM-head GEMV GPU gate (0-ULP + >=60ms warmup A/B/B/A + f64 oracles + GPU mutants)");
    const run_bf16_lmhead_gpu = b.addRunArtifact(bf16_lmhead_abba_test);
    run_bf16_lmhead_gpu.has_side_effects = true;
    gpu_bf16_lmhead_gate_step.dependOn(&run_bf16_lmhead_gpu.step);

    const generic_gemv_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_generic_gemv_parity.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    const generic_gemv_parity_test = b.addTest(.{
        .name = "turbonax-generic-gemv-parity",
        .root_module = generic_gemv_parity_mod,
        .filters = v2_filters,
    });
    const gpu_generic_gemv_compile_step = b.step("gpu-generic-gemv-compile", "Compile generic_dispatch.encodeGemv (.i8_b256f) M=1..4 GPU parity & mutant test");
    gpu_generic_gemv_compile_step.dependOn(&generic_gemv_parity_test.step);

    const gpu_generic_gemv_parity_step = b.step("gpu-generic-gemv-parity", "Run generic_dispatch.encodeGemv (.i8_b256f) M=1..4 0-ULP GPU parity & swapped-slot mutant test");
    const run_generic_gemv_parity = b.addRunArtifact(generic_gemv_parity_test);
    run_generic_gemv_parity.has_side_effects = true;
    gpu_generic_gemv_parity_step.dependOn(&run_generic_gemv_parity.step);

    // Prefill shared-expert dense stage-1 (L129) + attention gate-mul-quant (L215/L729) + QKV prep-quant (L267) GPU gate
    const prefill_shared_attn_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_prefill_shared_attn_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
        },
    });
    prefill_shared_attn_gate_mod.addAnonymousImport("v1_hint8_moe_fused_metal", .{
        .root_source_file = b.path("src/w8a8/hint8_moe_fused.metal"),
    });
    prefill_shared_attn_gate_mod.addAnonymousImport("v1_epilogue_metal", .{
        .root_source_file = b.path("src/qwen4/epilogue.metal"),
    });
    prefill_shared_attn_gate_mod.addAnonymousImport("v1_qsa_metal", .{
        .root_source_file = b.path("src/attention/qsa.metal"),
    });
    prefill_shared_attn_gate_mod.addAnonymousImport("v1_mpp_metal", .{
        .root_source_file = b.path("groups/common/mpp.metal"),
    });

    const prefill_shared_attn_parity_test = addStrictTest(b, .{
        .name = "turbonax-prefill-shared-attn-parity",
        .root_module = prefill_shared_attn_gate_mod,
        .filters = &.{"gpu-prefill-shared-attn-parity:"},
    });
    const prefill_shared_attn_abba_test = addStrictTest(b, .{
        .name = "turbonax-prefill-shared-attn-gate",
        .root_module = prefill_shared_attn_gate_mod,
        .filters = &.{"gpu-prefill-shared-attn-abba:"},
    });
    const gpu_prefill_shared_attn_compile_step = b.step("gpu-prefill-shared-attn-compile", "Compile prefill shared-expert + attn prep/epilogue GPU parity and A/B/B/A gate");
    gpu_prefill_shared_attn_compile_step.dependOn(&prefill_shared_attn_parity_test.step);
    gpu_prefill_shared_attn_compile_step.dependOn(&prefill_shared_attn_abba_test.step);

    const gpu_prefill_shared_attn_parity_step = b.step("gpu-prefill-shared-attn-parity", "Run L129/L215/L729/L267 GPU 0-ULP parity + mutant kills");
    const run_prefill_shared_attn_parity = b.addRunArtifact(prefill_shared_attn_parity_test);
    run_prefill_shared_attn_parity.has_side_effects = true;
    gpu_prefill_shared_attn_parity_step.dependOn(&run_prefill_shared_attn_parity.step);

    const gpu_prefill_shared_attn_gate_step = b.step("gpu-prefill-shared-attn-gate", "Run L129/L215/L729/L267 GPU gate (0-ULP + paired A/B/B/A)");
    const run_prefill_shared_attn_gpu = b.addRunArtifact(prefill_shared_attn_abba_test);
    run_prefill_shared_attn_gpu.has_side_effects = true;
    gpu_prefill_shared_attn_gate_step.dependOn(&run_prefill_shared_attn_gpu.step);

    // PR #14 MTP verify GPU gate (GDN verify_1disp + 7 QSA/Attn verify kernels, 100% in-tree v1)
    const pr14_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_pr14_mtp_verify_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
        },
    });
    pr14_gate_mod.addAnonymousImport("v1_epilogue_metal", .{
        .root_source_file = b.path("src/qwen4/epilogue.metal"),
    });
    pr14_gate_mod.addAnonymousImport("v1_qsa_metal", .{
        .root_source_file = b.path("src/attention/qsa.metal"),
    });
    pr14_gate_mod.addAnonymousImport("qs_kernel_h", .{
        .root_source_file = qs_dep.namedLazyPath("qs_kernel_h"),
    });
    pr14_gate_mod.addAnonymousImport("qsa_146_positive_control_metal", .{
        .root_source_file = b.path("tests/fixtures/qsa_146_positive_control.metal"),
    });

    const pr14_parity_test = addStrictTest(b, .{
        .name = "turbonax-pr14-mtp-verify-parity",
        .root_module = pr14_gate_mod,
        .filters = &.{"gpu-pr14-mtp-verify-parity:"},
    });
    const pr14_abba_test = addStrictTest(b, .{
        .name = "turbonax-pr14-mtp-verify-gate",
        .root_module = pr14_gate_mod,
        .filters = &.{"gpu-pr14-mtp-verify-abba:"},
    });
    const gpu_pr14_compile_step = b.step("gpu-pr14-compile", "Compile PR #14 MTP verify GPU parity and A/B/B/A gate");
    gpu_pr14_compile_step.dependOn(&pr14_parity_test.step);
    gpu_pr14_compile_step.dependOn(&pr14_abba_test.step);

    const gpu_pr14_parity_step = b.step("gpu-pr14-parity", "Run PR #14 MTP verify GPU 0-ULP parity + f64 oracles + 8 GPU mutants (no timing)");
    const run_pr14_parity = b.addRunArtifact(pr14_parity_test);
    run_pr14_parity.has_side_effects = true;
    gpu_pr14_parity_step.dependOn(&run_pr14_parity.step);

    const gpu_pr14_gate_step = b.step("gpu-pr14-gate", "Run PR #14 MTP verify GPU gate (0-ULP + 1-process A/B/B/A + f64 oracles + 8 GPU mutants)");
    const run_pr14_gpu = b.addRunArtifact(pr14_abba_test);
    run_pr14_gpu.has_side_effects = true;
    gpu_pr14_gate_step.dependOn(&run_pr14_gpu.step);

    const tree_dec_solo_parity_test = addStrictTest(b, .{
        .name = "turbonax-qsa-tree-dec-solo-parity",
        .root_module = pr14_gate_mod,
        .filters = &.{"gpu-qsa-tree-dec-solo-parity:"},
    });
    const gpu_tree_dec_solo_parity_compile_step = b.step("gpu-qsa-tree-dec-solo-parity-compile", "Compile QSA TreeDecSoloMultiq W=2..8 0-ULP parity GPU gate");
    gpu_tree_dec_solo_parity_compile_step.dependOn(&tree_dec_solo_parity_test.step);

    const gpu_tree_dec_solo_parity_step = b.step("gpu-qsa-tree-dec-solo-parity", "Run QSA TreeDecSoloMultiq W=2..8 0-ULP parity vs v1 + f64 oracle + 2 GPU mutants");
    const run_tree_dec_solo_parity = b.addRunArtifact(tree_dec_solo_parity_test);
    run_tree_dec_solo_parity.has_side_effects = true;
    gpu_tree_dec_solo_parity_step.dependOn(&run_tree_dec_solo_parity.step);

    const tree_dec_solo_rep_test = addStrictTest(b, .{
        .name = "turbonax-qsa-tree-dec-solo-repeatability",
        .root_module = pr14_gate_mod,
        .filters = &.{"gpu-qsa-tree-dec-solo-repeatability:"},
    });
    const gpu_tree_dec_solo_rep_compile_step = b.step("gpu-qsa-tree-dec-solo-repeatability-parity-compile", "Compile QSA d2_rawml positive control (160 TGs) + TreeDecSoloMultiq w8/w6 (80/160/512 TGs) & DecodePartsTree (M=7,8) 999x repeatability GPU gate");
    gpu_tree_dec_solo_rep_compile_step.dependOn(&tree_dec_solo_rep_test.step);

    const gpu_tree_dec_solo_rep_step = b.step("gpu-qsa-tree-dec-solo-repeatability-parity", "Run QSA d2_rawml positive control (160 TGs) + TreeDecSoloMultiq w8/w6 (80/160/512 TGs) & DecodePartsTree (M=7,8) 999x repeatability GPU gate");
    const run_tree_dec_solo_rep = b.addRunArtifact(tree_dec_solo_rep_test);
    run_tree_dec_solo_rep.has_side_effects = true;
    gpu_tree_dec_solo_rep_step.dependOn(&run_tree_dec_solo_rep.step);

    // Issue #38 speculative-verify vs sequential M=1 0-ULP GPU parity gate
    const issue38_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_issue38_draft_parity_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_quant", .module = quant_mod },
        },
    });
    const issue38_parity_test = addStrictTest(b, .{
        .name = "turbonax-issue38-draft-parity",
        .root_module = issue38_gate_mod,
        .filters = &.{"gpu-issue38-parity:"},
    });
    const gpu_issue38_compile_step = b.step("gpu-issue38-compile", "Compile Issue #38 speculative-verify vs sequential M=1 0-ULP GPU parity gate without running it");
    gpu_issue38_compile_step.dependOn(&b.addInstallArtifact(issue38_parity_test, .{}).step);
    const gpu_issue38_parity_step = b.step("gpu-issue38-parity", "Run Issue #38 speculative-verify vs sequential M=1 0-ULP GPU parity gate");
    const run_issue38_parity = b.addRunArtifact(issue38_parity_test);
    run_issue38_parity.has_side_effects = true;
    gpu_issue38_parity_step.dependOn(&run_issue38_parity.step);

    // PR #15 DFlash2 + M=4..8 MoE + GDN linear/tree verify + Q2 LM-head GPU gate
    // (100% self-contained: verbatim served 14487ec6 Metal snippets are SHA-256 pinned in tests/data/v1_dflash2_14487ec6/)
    const pr15_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_pr15_dflash2_verify_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_dflash2", .module = dflash2_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
        },
    });
    pr15_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{ .root_source_file = b.path("src/hint4l/moe.metal") });
    pr15_gate_mod.addAnonymousImport("v1_hint4l_moe_zig", .{ .root_source_file = b.path("src/hint4l/moe.zig") });
    pr15_gate_mod.addAnonymousImport("v1_epilogue_metal", .{ .root_source_file = b.path("src/qwen4/epilogue.metal") });
    pr15_gate_mod.addAnonymousImport("v1_hint8_decode_metal", .{ .root_source_file = b.path("src/w8a8/hint8_decode.metal") });
    pr15_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });

    const pr15_parity_test = addStrictTest(b, .{
        .name = "turbonax-pr15-dflash2-verify-parity",
        .root_module = pr15_gate_mod,
        .filters = &.{"gpu-pr15-dflash2-verify-parity:"},
    });
    const pr15_abba_test = addStrictTest(b, .{
        .name = "turbonax-pr15-dflash2-verify-gate",
        .root_module = pr15_gate_mod,
        .filters = &.{"gpu-pr15-dflash2-verify-abba:"},
    });
    const gpu_pr15_compile_step = b.step("gpu-pr15-compile", "Compile PR #15 DFlash2 + M=4..12 verify + Q2 LM-head GPU parity and A/B/B/A gate");
    gpu_pr15_compile_step.dependOn(&b.addInstallArtifact(pr15_parity_test, .{}).step);
    gpu_pr15_compile_step.dependOn(&pr15_abba_test.step);

    const gpu_pr15_parity_step = b.step("gpu-pr15-parity", "Run PR #15 GPU 0-ULP parity + f64 oracles + 20 sentinel GPU mutants (correctness only, no timing)");
    const run_pr15_parity = b.addRunArtifact(pr15_parity_test);
    run_pr15_parity.has_side_effects = true;
    gpu_pr15_parity_step.dependOn(&run_pr15_parity.step);

    const gpu_pr15_gate_step = b.step("gpu-pr15-gate", "Run PR #15 GPU gate (0-ULP + 1-process M5 Ultra A/B/B/A + f64 oracles + 20 sentinel GPU mutants)");
    const run_pr15_gpu = b.addRunArtifact(pr15_abba_test);
    run_pr15_gpu.has_side_effects = true;
    gpu_pr15_gate_step.dependOn(&run_pr15_gpu.step);

    const dflash2_kgdag_parity_test = addStrictTest(b, .{
        .name = "turbonax-dflash2-kgdag-parity",
        .root_module = pr15_gate_mod,
        .filters = &.{"gpu-dflash2-kgdag-parity:"},
    });
    const dflash2_kgdag_abba_test = addStrictTest(b, .{
        .name = "turbonax-dflash2-kgdag-gate",
        .root_module = pr15_gate_mod,
        .filters = &.{"gpu-dflash2-kgdag-abba:"},
    });
    const gpu_dflash2_kgdag_compile_step = b.step("gpu-dflash2-kgdag-compile", "Compile Family-C DFlash2 shared-KGDAG GPU parity and A/B/B/A gate");
    gpu_dflash2_kgdag_compile_step.dependOn(&b.addInstallArtifact(dflash2_kgdag_parity_test, .{}).step);
    gpu_dflash2_kgdag_compile_step.dependOn(&dflash2_kgdag_abba_test.step);

    const gpu_dflash2_kgdag_parity_step = b.step("gpu-dflash2-kgdag-parity", "Run Family-C DFlash2 0-ULP parity + generic L=5..7 + f64 SDPA oracle + 12 GPU mutants (no timing)");
    const run_dflash2_kgdag_parity = b.addRunArtifact(dflash2_kgdag_parity_test);
    run_dflash2_kgdag_parity.has_side_effects = true;
    gpu_dflash2_kgdag_parity_step.dependOn(&run_dflash2_kgdag_parity.step);

    const gpu_dflash2_kgdag_gate_step = b.step("gpu-dflash2-kgdag-gate", "Run Family-C DFlash2 1-process M5 Ultra A/B/B/A speed gate (394 served rows + L=5..7 generic probe)");
    const run_dflash2_kgdag_gpu = b.addRunArtifact(dflash2_kgdag_abba_test);
    run_dflash2_kgdag_gpu.has_side_effects = true;
    gpu_dflash2_kgdag_gate_step.dependOn(&run_dflash2_kgdag_gpu.step);

    const dflash2_selector_abba_test = addStrictTest(b, .{
        .name = "turbonax-dflash2-selector-gate",
        .root_module = pr15_gate_mod,
        .filters = &.{"gpu-dflash2-selector-abba:"},
    });
    const gpu_dflash2_selector_compile_step = b.step("gpu-dflash2-selector-compile", "Compile 7-row DFlash2 selector (L117 edges_probs + L174 sampled_select) GPU speed gate");
    gpu_dflash2_selector_compile_step.dependOn(&b.addInstallArtifact(dflash2_selector_abba_test, .{}).step);
    const gpu_dflash2_selector_gate_step = b.step("gpu-dflash2-selector-gate", "Run 7-row DFlash2 selector M5 Ultra speed gate + OOB bound checks");
    const run_dflash2_selector_gpu = b.addRunArtifact(dflash2_selector_abba_test);
    run_dflash2_selector_gpu.has_side_effects = true;
    gpu_dflash2_selector_gate_step.dependOn(&run_dflash2_selector_gpu.step);

    // Wave 11 Hybrid Hot/Cold BF16 NAX HINT4L MoE GPU parity & A/B/B/A gate (`1 <= M <= 511`, `T_HOT=4`)
    const hybrid_moe_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_hint4l_moe_hybrid_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
        },
    });
    hybrid_moe_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{ .root_source_file = b.path("src/hint4l/moe.metal") });
    hybrid_moe_gate_mod.addAnonymousImport("v1_hint4l_moe_zig", .{ .root_source_file = b.path("src/hint4l/moe.zig") });
    hybrid_moe_gate_mod.addAnonymousImport("v1_hint4l_lut_metal", .{ .root_source_file = b.path("src/hint4l/lut.metal") });
    hybrid_moe_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });

    const hybrid_moe_parity_test = addStrictTest(b, .{
        .name = "turbonax-hint4l-moe-hybrid-parity",
        .root_module = hybrid_moe_gate_mod,
        .filters = &.{"gpu-hint4l-moe-hybrid-parity:"},
    });
    const hybrid_moe_abba_test = addStrictTest(b, .{
        .name = "turbonax-hint4l-moe-hybrid-gate",
        .root_module = hybrid_moe_gate_mod,
        .filters = &.{"gpu-hint4l-moe-hybrid-abba:"},
    });
    const gpu_hybrid_moe_compile_step = b.step("gpu-hint4l-moe-hybrid-compile", "Compile Wave 11 Hybrid Hot/Cold MoE GPU parity and A/B/B/A gate");
    gpu_hybrid_moe_compile_step.dependOn(&b.addInstallArtifact(hybrid_moe_parity_test, .{}).step);
    gpu_hybrid_moe_compile_step.dependOn(&hybrid_moe_abba_test.step);

    const gpu_hybrid_moe_parity_step = b.step("gpu-hint4l-moe-hybrid-parity", "Run Wave 11 Hybrid Hot/Cold MoE GPU 0-ULP parity + f64 oracle + 4 GPU mutants");
    const run_hybrid_moe_parity = b.addRunArtifact(hybrid_moe_parity_test);
    run_hybrid_moe_parity.has_side_effects = true;
    gpu_hybrid_moe_parity_step.dependOn(&run_hybrid_moe_parity.step);

    const gpu_hybrid_moe_gate_step = b.step("gpu-hint4l-moe-hybrid-gate", "Run Wave 11 Hybrid Hot/Cold MoE GPU 0-ULP parity + A/B/B/A timing gate");
    const run_hybrid_moe_gpu = b.addRunArtifact(hybrid_moe_abba_test);
    run_hybrid_moe_gpu.has_side_effects = true;
    gpu_hybrid_moe_gate_step.dependOn(&run_hybrid_moe_gpu.step);

    // Production Bit-Identical Inline 4-bit HINT4L-G16 Coop Stage-1 (`f1`, M in 512..4096)
    const moe_inline_s1_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_moe_inline_s1_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "sign_lut", .module = sign_lut_mod },
        },
    });
    moe_inline_s1_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{ .root_source_file = b.path("src/hint4l/moe.metal") });
    moe_inline_s1_gate_mod.addAnonymousImport("v1_hint4l_lut_metal", .{ .root_source_file = b.path("src/hint4l/lut.metal") });

    const moe_inline_s1_parity_test = addStrictTest(b, .{
        .name = "turbonax-moe-inline-s1-parity",
        .root_module = moe_inline_s1_gate_mod,
        .filters = &.{"gpu-moe-inline-s1-parity:"},
    });
    const moe_inline_s1_abba_test = addStrictTest(b, .{
        .name = "turbonax-moe-inline-s1-gate",
        .root_module = moe_inline_s1_gate_mod,
        .filters = &.{"gpu-moe-inline-s1-gate:"},
    });
    const gpu_moe_inline_s1_compile_step = b.step("gpu-moe-inline-s1-compile", "Compile inline 4-bit Coop Stage-1 (f1) GPU parity, mutant, and A/B/B/A gate");
    gpu_moe_inline_s1_compile_step.dependOn(&moe_inline_s1_parity_test.step);
    gpu_moe_inline_s1_compile_step.dependOn(&moe_inline_s1_abba_test.step);

    const gpu_moe_inline_s1_parity_step = b.step("gpu-moe-inline-s1-parity", "Run inline 4-bit Coop Stage-1 (f1) 0-ULP GPU parity + 2 GPU mutants (no timing)");
    const run_moe_inline_s1_parity = b.addRunArtifact(moe_inline_s1_parity_test);
    run_moe_inline_s1_parity.has_side_effects = true;
    gpu_moe_inline_s1_parity_step.dependOn(&run_moe_inline_s1_parity.step);

    const gpu_moe_inline_s1_gate_step = b.step("gpu-moe-inline-s1-gate", "Run inline 4-bit Coop Stage-1 (f1) M5 Ultra paired A/B/B/A timing gate + 0-ULP parity");
    const run_moe_inline_s1_gpu = b.addRunArtifact(moe_inline_s1_abba_test);
    run_moe_inline_s1_gpu.has_side_effects = true;
    gpu_moe_inline_s1_gate_step.dependOn(&run_moe_inline_s1_gpu.step);

    // Production Bit-Identical Inline 4-bit HINT4L-G16 Coop Stage-2 DET5 (`bm32` & `bm64`, M in 512..4096)
    const moe_inline_s2_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_moe_inline_s2_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "sign_lut", .module = sign_lut_mod },
        },
    });
    moe_inline_s2_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{ .root_source_file = b.path("src/hint4l/moe.metal") });
    moe_inline_s2_gate_mod.addAnonymousImport("v1_hint4l_lut_metal", .{ .root_source_file = b.path("src/hint4l/lut.metal") });

    const moe_inline_s2_parity_test = addStrictTest(b, .{
        .name = "turbonax-moe-inline-s2-parity",
        .root_module = moe_inline_s2_gate_mod,
        .filters = &.{"gpu-moe-inline-s2-parity:"},
    });
    const moe_inline_s2_abba_test = addStrictTest(b, .{
        .name = "turbonax-moe-inline-s2-gate",
        .root_module = moe_inline_s2_gate_mod,
        .filters = &.{"gpu-moe-inline-s2-gate:"},
    });
    const gpu_moe_inline_s2_compile_step = b.step("gpu-moe-inline-s2-compile", "Compile inline 4-bit Coop Stage-2 DET5 GPU parity, mutant, and A/B/B/A gate");
    gpu_moe_inline_s2_compile_step.dependOn(&moe_inline_s2_parity_test.step);
    gpu_moe_inline_s2_compile_step.dependOn(&moe_inline_s2_abba_test.step);

    const gpu_moe_inline_s2_parity_step = b.step("gpu-moe-inline-s2-parity", "Run inline 4-bit Coop Stage-2 DET5 0-ULP GPU parity + edge rows + 2 GPU mutants (no timing)");
    const run_moe_inline_s2_parity = b.addRunArtifact(moe_inline_s2_parity_test);
    run_moe_inline_s2_parity.has_side_effects = true;
    gpu_moe_inline_s2_parity_step.dependOn(&run_moe_inline_s2_parity.step);

    const gpu_moe_inline_s2_gate_step = b.step("gpu-moe-inline-s2-gate", "Run inline 4-bit Coop Stage-2 DET5 M5 Ultra paired A/B/B/A timing gate (bm32 + bm64) + 0-ULP parity");
    const run_moe_inline_s2_gpu = b.addRunArtifact(moe_inline_s2_abba_test);
    run_moe_inline_s2_gpu.has_side_effects = true;
    gpu_moe_inline_s2_gate_step.dependOn(&run_moe_inline_s2_gpu.step);

    // Inline 4-bit HINT4L-G16 Coop Stage-1 (dual-wb) & Stage-2 (bm64) Crossover Gate (`M in 3402..8192`)
    const moe_inline_crossover_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_moe_inline_crossover_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "sign_lut", .module = sign_lut_mod },
        },
    });
    moe_inline_crossover_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{ .root_source_file = b.path("src/hint4l/moe.metal") });
    moe_inline_crossover_gate_mod.addAnonymousImport("v1_hint4l_lut_metal", .{ .root_source_file = b.path("src/hint4l/lut.metal") });

    const moe_inline_crossover_parity_test = addStrictTest(b, .{
        .name = "turbonax-moe-inline-crossover-parity",
        .root_module = moe_inline_crossover_gate_mod,
        .filters = &.{"gpu-moe-inline-crossover-parity:"},
    });
    const gpu_moe_inline_crossover_compile_step = b.step("gpu-moe-inline-crossover-compile", "Compile inline 4-bit S1 (dual-wb) & S2 (bm64) parity test");
    gpu_moe_inline_crossover_compile_step.dependOn(&moe_inline_crossover_parity_test.step);

    const gpu_moe_inline_crossover_parity_step = b.step("gpu-moe-inline-crossover-parity", "Run inline 4-bit S1 (dual-wb) & S2 (bm64) 0-ULP parity + boundaries + 3 S1 mutants (no timing)");
    const run_moe_inline_crossover_parity = b.addRunArtifact(moe_inline_crossover_parity_test);
    run_moe_inline_crossover_parity.has_side_effects = true;
    gpu_moe_inline_crossover_parity_step.dependOn(&run_moe_inline_crossover_parity.step);

    const no_float_atomics_test = addStrictTest(b, .{
        .name = "turbonax-no-float-atomics-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/no_float_atomics_test.zig"),
            .target = host_target,
            .optimize = optimize,
        }),
    });
    const run_no_float_atomics = b.addRunArtifact(no_float_atomics_test);
    run_no_float_atomics.setCwd(b.path("."));
    addTrackedFileInputs(b, run_no_float_atomics, groups_files, &.{".qkh.hpp"});
    v2_step.dependOn(&run_no_float_atomics.step);
    step.dependOn(&run_no_float_atomics.step);

    // Parameterized MLX Affine BF16 Matmul + Row-Selective Embedding Gather GPU Parity & Speed Gate
    const nax_bf16_affine_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_nax_bf16_affine_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
        },
    });
    const nax_bf16_affine_parity_test = addStrictTest(b, .{
        .name = "turbonax-nax-bf16-affine-parity",
        .root_module = nax_bf16_affine_gate_mod,
        .filters = &.{"gpu-nax-bf16-affine-parity:"},
    });
    const nax_bf16_affine_abba_test = addStrictTest(b, .{
        .name = "turbonax-nax-bf16-affine-gate",
        .root_module = nax_bf16_affine_gate_mod,
        .filters = &.{"gpu-nax-bf16-affine-abba:"},
    });
    const gpu_nax_bf16_affine_compile_step = b.step("gpu-nax-bf16-affine-compile", "Compile parameterized MLX affine BF16 GPU parity and A/B/B/A gate");
    gpu_nax_bf16_affine_compile_step.dependOn(&nax_bf16_affine_parity_test.step);
    gpu_nax_bf16_affine_compile_step.dependOn(&nax_bf16_affine_abba_test.step);

    const gpu_nax_bf16_affine_parity_step = b.step("gpu-nax-bf16-affine-parity", "Run parameterized MLX affine BF16 GPU 0-ULP parity + f64 oracle + rt_jit==0 + 5 GPU mutants");
    const run_nax_bf16_affine_parity = b.addRunArtifact(nax_bf16_affine_parity_test);
    run_nax_bf16_affine_parity.has_side_effects = true;
    gpu_nax_bf16_affine_parity_step.dependOn(&run_nax_bf16_affine_parity.step);

    const gpu_nax_bf16_affine_gate_step = b.step("gpu-nax-bf16-affine-gate", "Run parameterized MLX affine BF16 GPU 0-ULP parity + M5 Ultra A/B/B/A speed gate vs MLX 0.33.0");
    const run_nax_bf16_affine_gpu = b.addRunArtifact(nax_bf16_affine_abba_test);
    run_nax_bf16_affine_gpu.has_side_effects = true;
    gpu_nax_bf16_affine_gate_step.dependOn(&run_nax_bf16_affine_gpu.step);

    // Deterministic BF16/Q4_G64 MoE Stage-2 Scatter Gate (#77: 20x repeatability + overflow f64 oracle + report-only speed)
    const bf16_moe_det_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_bf16_moe_det_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        },
    });
    const bf16_moe_det_parity_test = addStrictTest(b, .{
        .name = "turbonax-bf16-moe-det-parity",
        .root_module = bf16_moe_det_gate_mod,
        .filters = &.{"gpu-bf16-moe-det-parity:"},
    });
    const bf16_moe_det_gate_test = addStrictTest(b, .{
        .name = "turbonax-bf16-moe-det-gate",
        .root_module = bf16_moe_det_gate_mod,
        .filters = &.{"gpu-bf16-moe-det-gate:"},
    });
    const gpu_bf16_moe_det_compile_step = b.step("gpu-bf16-moe-det-compile", "Compile deterministic BF16/Q4_G64 MoE scatter parity and repeatability gate");
    gpu_bf16_moe_det_compile_step.dependOn(&bf16_moe_det_parity_test.step);
    gpu_bf16_moe_det_compile_step.dependOn(&bf16_moe_det_gate_test.step);

    const gpu_bf16_moe_det_parity_step = b.step("gpu-bf16-moe-det-parity", "Run deterministic BF16/Q4_G64 MoE scatter overflow f64 oracle & repeatability parity");
    const run_bf16_moe_det_parity = b.addRunArtifact(bf16_moe_det_parity_test);
    run_bf16_moe_det_parity.has_side_effects = true;
    gpu_bf16_moe_det_parity_step.dependOn(&run_bf16_moe_det_parity.step);

    const gpu_bf16_moe_det_gate_step = b.step("gpu-bf16-moe-det-gate", "Run deterministic BF16/Q4_G64 MoE scatter 20x repeatability + positive control");
    const run_bf16_moe_det_gate = b.addRunArtifact(bf16_moe_det_gate_test);
    run_bf16_moe_det_gate.has_side_effects = true;
    gpu_bf16_moe_det_gate_step.dependOn(&run_bf16_moe_det_gate.step);

    // BF16 MoE Decode (`src/w8a8/bf16_moe.metal`, all 26 S1/S2 graphs) GPU 0-ULP Parity, Mutants & `-Dmicrobench` Speed Gate
    const bf16_moe_decode_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_bf16_moe_decode_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "microbench_core", .module = mb_core_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    const bf16_moe_decode_parity_test = addStrictTest(b, .{
        .name = "turbonax-bf16-moe-decode-parity",
        .root_module = bf16_moe_decode_gate_mod,
        .filters = &.{"gpu-bf16-moe-decode-parity:"},
    });
    const bf16_moe_decode_gate_test = addStrictTest(b, .{
        .name = "turbonax-bf16-moe-decode-gate",
        .root_module = bf16_moe_decode_gate_mod,
        .filters = &.{"gpu-bf16-moe-decode-abba:"},
    });
    const gpu_bf16_moe_decode_compile_step = b.step("gpu-bf16-moe-decode-compile", "Compile BF16 MoE decode GPU parity and speed gate binaries");
    gpu_bf16_moe_decode_compile_step.dependOn(&b.addInstallArtifact(bf16_moe_decode_parity_test, .{}).step);
    gpu_bf16_moe_decode_compile_step.dependOn(&b.addInstallArtifact(bf16_moe_decode_gate_test, .{}).step);

    const gpu_bf16_moe_decode_parity_step = b.step("gpu-bf16-moe-decode-parity", "Run BF16 MoE decode GPU 0-ULP parity across all 3 served graphs + 2 kernel mutants");
    const run_bf16_moe_decode_parity = b.addRunArtifact(bf16_moe_decode_parity_test);
    run_bf16_moe_decode_parity.has_side_effects = true;
    gpu_bf16_moe_decode_parity_step.dependOn(&run_bf16_moe_decode_parity.step);

    const gpu_bf16_moe_decode_gate_step = b.step("gpu-bf16-moe-decode-gate", "Run BF16 MoE decode standard -Dmicrobench paired speed gate");
    const run_bf16_moe_decode_gate = b.addRunArtifact(bf16_moe_decode_gate_test);
    run_bf16_moe_decode_gate.has_side_effects = true;
    gpu_bf16_moe_decode_gate_step.dependOn(&run_bf16_moe_decode_gate.step);

    // MLX-Exact Two-Launch oQ4e MoE Decode (`M = 1..16`) GPU 0-ULP Parity, 6 Mutants & M5 Ultra Speed Gate
    const oq4e_moe_decode_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_oq4e_moe_decode_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        },
    });
    const oq4e_moe_decode_parity_test = addStrictTest(b, .{
        .name = "turbonax-oq4e-moe-decode-parity",
        .root_module = oq4e_moe_decode_gate_mod,
        .filters = &.{"oq4e moe decode parity:"},
    });
    const oq4e_moe_decode_speed_test = addStrictTest(b, .{
        .name = "turbonax-oq4e-moe-decode-speed",
        .root_module = oq4e_moe_decode_gate_mod,
        .filters = &.{"oq4e moe decode speed:"},
    });
    const install_oq4e_moe_decode_parity = b.addInstallArtifact(oq4e_moe_decode_parity_test, .{});
    const gpu_oq4e_moe_decode_compile_step = b.step("gpu-oq4e-moe-decode-compile", "Compile MLX-exact two-launch oQ4e MoE decode GPU parity and speed binaries");
    gpu_oq4e_moe_decode_compile_step.dependOn(&install_oq4e_moe_decode_parity.step);
    gpu_oq4e_moe_decode_compile_step.dependOn(&oq4e_moe_decode_speed_test.step);

    const gpu_oq4e_moe_decode_parity_step = b.step("gpu-oq4e-moe-decode-parity", "Run MLX-exact two-launch oQ4e MoE decode GPU 0-ULP parity, red-first, row invariance & 6 mutants");
    const run_oq4e_moe_decode_parity = b.addRunArtifact(oq4e_moe_decode_parity_test);
    run_oq4e_moe_decode_parity.has_side_effects = true;
    gpu_oq4e_moe_decode_parity_step.dependOn(&run_oq4e_moe_decode_parity.step);

    const gpu_oq4e_moe_decode_speed_step = b.step("gpu-oq4e-moe-decode-speed", "Run MLX-exact two-launch oQ4e MoE decode standard speed gate (M=1..16)");
    const run_oq4e_moe_decode_speed = b.addRunArtifact(oq4e_moe_decode_speed_test);
    run_oq4e_moe_decode_speed.has_side_effects = true;
    gpu_oq4e_moe_decode_speed_step.dependOn(&run_oq4e_moe_decode_speed.step);

    // Epic qwen4#208 Slice 4: Unified MoE Decode (M=1) + Verify (M=2..16) 0-ULP Parity Gate (HINT8, HINT4L, oQ4e)
    const moe_unified_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_moe_unified_parity_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
        },
    });
    const moe_unified_parity_test = addStrictTest(b, .{
        .name = "turbonax-moe-unified-parity",
        .root_module = moe_unified_parity_mod,
        .filters = &.{"moe unified parity:"},
    });
    const gpu_moe_unified_parity_compile_step = b.step("gpu-moe-unified-compile", "Compile Unified MoE Decode (M=1) + Verify (M=2..16) 0-ULP parity gate without touching GPU");
    gpu_moe_unified_parity_compile_step.dependOn(&b.addInstallArtifact(moe_unified_parity_test, .{}).step);

    const gpu_moe_unified_parity_step = b.step("gpu-moe-unified-parity", "Run Unified MoE Decode (M=1) + Verify (M=2..16) 0-ULP parity gate across HINT8, HINT4L, and oQ4e");
    const run_moe_unified_parity = b.addRunArtifact(moe_unified_parity_test);
    run_moe_unified_parity.has_side_effects = true;
    gpu_moe_unified_parity_step.dependOn(&run_moe_unified_parity.step);

    // Split-K dense_int8 + NaxW8A16Core GPU Parity, Mutant & Paired A/B/B/A Gate
    const splitk_w8a16_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_splitk_w8a16_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_dense_int8", .module = dense_int8_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    splitk_w8a16_gate_mod.addAnonymousImport("v1_gemm_metal", .{ .root_source_file = b.path("src/kernels/gemm.metal") });
    splitk_w8a16_gate_mod.addAnonymousImport("v1_reduce_metal", .{ .root_source_file = b.path("src/kernels/reduce.metal") });
    splitk_w8a16_gate_mod.addAnonymousImport("v1_w8a16_b256_metal", .{ .root_source_file = b.path("src/w8a8/hint8_w8a16_b256.metal") });
    splitk_w8a16_gate_mod.addAnonymousImport("v1_w8a16_hw_metal", .{ .root_source_file = b.path("src/w8a8/hint8_w8a16_hw.metal") });
    splitk_w8a16_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });
    splitk_w8a16_gate_mod.addImport("v1_sign_lut", sign_lut_mod);
    const splitk_w8a16_parity_test = addStrictTest(b, .{
        .name = "turbonax-splitk-w8a16-parity",
        .root_module = splitk_w8a16_gate_mod,
        .filters = &.{"gpu-splitk-w8a16-parity:"},
    });
    const splitk_w8a16_gate_test = addStrictTest(b, .{
        .name = "turbonax-splitk-w8a16-gate",
        .root_module = splitk_w8a16_gate_mod,
        .filters = &.{"gpu-splitk-w8a16-abba:"},
    });
    const gpu_splitk_w8a16_compile_step = b.step("gpu-splitk-w8a16-compile", "Compile split-K dense_int8 and NaxW8A16Core GPU parity and speed gate");
    gpu_splitk_w8a16_compile_step.dependOn(&splitk_w8a16_parity_test.step);
    gpu_splitk_w8a16_compile_step.dependOn(&splitk_w8a16_gate_test.step);

    const gpu_splitk_w8a16_parity_step = b.step("gpu-splitk-w8a16-parity", "Run split-K dense_int8 and NaxW8A16Core 0-ULP GPU parity + f64 oracle + 4 GPU mutants");
    const run_splitk_w8a16_parity = b.addRunArtifact(splitk_w8a16_parity_test);
    run_splitk_w8a16_parity.has_side_effects = true;
    gpu_splitk_w8a16_parity_step.dependOn(&run_splitk_w8a16_parity.step);

    const gpu_splitk_w8a16_gate_step = b.step("gpu-splitk-w8a16-gate", "Run split-K dense_int8 and NaxW8A16Core paired A/B/B/A speed gate vs v1 Metal");
    const run_splitk_w8a16_gate = b.addRunArtifact(splitk_w8a16_gate_test);
    run_splitk_w8a16_gate.has_side_effects = true;
    gpu_splitk_w8a16_gate_step.dependOn(&run_splitk_w8a16_gate.step);

    // Package A (`groups/attn/`) GPU 0-ULP Parity, Rule-7 QSA Parity, Mutant & Speed Gate
    const pkg_a_attn_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_pkg_a_attn_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "microbench_core", .module = mb_core_mod },
            .{ .name = "turbonax_attn", .module = attn_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    pkg_a_attn_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });
    pkg_a_attn_gate_mod.addAnonymousImport("v1_int8_attn_quant_metal", .{ .root_source_file = b.path("src/dit/int8_attn_quant.metal") });
    pkg_a_attn_gate_mod.addAnonymousImport("v1_int8_attn_vprep_metal", .{ .root_source_file = b.path("src/dit/int8_attn_vprep.metal") });
    pkg_a_attn_gate_mod.addAnonymousImport("v1_int8_attn_metal", .{ .root_source_file = b.path("src/dit/int8_attn.metal") });

    const pkg_a_attn_parity_test = addStrictTest(b, .{
        .name = "turbonax-pkg-a-attn-parity",
        .root_module = pkg_a_attn_gate_mod,
        .filters = &.{"gpu-pkg-a-attn-parity:"},
    });
    const pkg_a_attn_abba_test = addStrictTest(b, .{
        .name = "turbonax-pkg-a-attn-abba",
        .root_module = pkg_a_attn_gate_mod,
        .filters = &.{"gpu-pkg-a-attn-abba:"},
    });
    const install_pkg_a_attn_parity = b.addInstallArtifact(pkg_a_attn_parity_test, .{});
    const install_pkg_a_attn_abba = b.addInstallArtifact(pkg_a_attn_abba_test, .{});
    const gpu_pkg_a_attn_compile_step = b.step("gpu-pkg-a-attn-compile", "Compile Package A attention & DiT GPU parity, mutant & A/B/B/A speed gates");
    gpu_pkg_a_attn_compile_step.dependOn(&install_pkg_a_attn_parity.step);
    gpu_pkg_a_attn_compile_step.dependOn(&install_pkg_a_attn_abba.step);

    const gpu_pkg_a_attn_parity_step = b.step("gpu-pkg-a-attn-parity", "Run Package A attention & DiT 0-ULP GPU parity, Rule-7 QSA parity & mutant gate");
    const run_pkg_a_attn_parity = b.addRunArtifact(pkg_a_attn_parity_test);
    run_pkg_a_attn_parity.has_side_effects = true;
    gpu_pkg_a_attn_parity_step.dependOn(&run_pkg_a_attn_parity.step);

    const gpu_pkg_a_attn_gate_step = b.step("gpu-pkg-a-attn-gate", "Run Package A attention & DiT null-validated paired A/B/B/A GPU speed gate");
    const run_pkg_a_attn_abba = b.addRunArtifact(pkg_a_attn_abba_test);
    run_pkg_a_attn_abba.has_side_effects = true;
    gpu_pkg_a_attn_gate_step.dependOn(&run_pkg_a_attn_abba.step);

    // 1M-context QSA (>256K / 1,048,576 tokens) synthetic CPU-ref + Metal GPU overflow & parity gate
    const qsa_1m_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/qsa_1m_context_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_1m_test = addStrictTest(b, .{
        .name = "turbonax-qsa-1m-test",
        .root_module = qsa_1m_gate_mod,
    });
    const install_qsa_1m_test = b.addInstallArtifact(qsa_1m_test, .{});
    const gpu_qsa_1m_compile_step = b.step("gpu-qsa-1m-compile", "Compile 1M-context QSA synthetic GPU overflow & parity gate");
    gpu_qsa_1m_compile_step.dependOn(&install_qsa_1m_test.step);

    const gpu_qsa_1m_test_step = b.step("gpu-qsa-1m-test", "Run 1M-context QSA synthetic GPU overflow & parity gate");
    const gpu_qsa_1m_parity_step = b.step("gpu-qsa-1m-parity", "Alias of gpu-qsa-1m-test so batch gpu-*-parity sweeps include 1M QSA");
    const run_qsa_1m_test = b.addRunArtifact(qsa_1m_test);
    run_qsa_1m_test.has_side_effects = true;
    gpu_qsa_1m_test_step.dependOn(&run_qsa_1m_test.step);
    gpu_qsa_1m_parity_step.dependOn(&run_qsa_1m_test.step);

    // Batched linear-verify sparse QSA decode (M=1..8) 0-ULP parity & paired A/B/B/A speed gate
    const qsa_decode_batched_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qsa_decode_batched_parity.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_decode_batched_parity_test = addStrictTest(b, .{
        .name = "turbonax-qsa-decode-batched-parity",
        .root_module = qsa_decode_batched_mod,
        .filters = &.{"gpu-qsa-decode-batched-parity:"},
    });
    const qsa_decode_batched_speed_test = addStrictTest(b, .{
        .name = "turbonax-qsa-decode-batched-speed",
        .root_module = qsa_decode_batched_mod,
        .filters = &.{"gpu-qsa-decode-batched-speed:"},
    });
    const gpu_qsa_decode_batched_compile_step = b.step("gpu-qsa-decode-batched-compile", "Compile batched QSA decode parity and speed gates without touching GPU");
    gpu_qsa_decode_batched_compile_step.dependOn(&b.addInstallArtifact(qsa_decode_batched_parity_test, .{}).step);
    gpu_qsa_decode_batched_compile_step.dependOn(&b.addInstallArtifact(qsa_decode_batched_speed_test, .{}).step);

    const gpu_qsa_decode_batched_parity_step = b.step("gpu-qsa-decode-batched-parity", "Run batched linear-verify sparse QSA decode 0-ULP parity vs M=1");
    const run_qsa_decode_batched_parity = b.addRunArtifact(qsa_decode_batched_parity_test);
    run_qsa_decode_batched_parity.has_side_effects = true;
    gpu_qsa_decode_batched_parity_step.dependOn(&run_qsa_decode_batched_parity.step);

    const gpu_qsa_decode_batched_speed_step = b.step("gpu-qsa-decode-batched-speed", "Run batched linear-verify sparse QSA decode paired A/B/B/A M=1..8 micro-timing");
    const run_qsa_decode_batched_speed = b.addRunArtifact(qsa_decode_batched_speed_test);
    run_qsa_decode_batched_speed.has_side_effects = true;
    gpu_qsa_decode_batched_speed_step.dependOn(&run_qsa_decode_batched_speed.step);

    // Function-constant specialization 0-ULP GPU parity, fail-closed refusal, and zero-request-compile proof (Tier 1 + Tier 2)
    const fn_const_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_fn_const_parity.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_quant", .module = quant_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_dense_int8", .module = dense_int8_mod },
        },
    });
    const fn_const_parity_test = addStrictTest(b, .{
        .name = "turbonax-fn-const-parity",
        .root_module = fn_const_parity_mod,
        .filters = &.{"gpu-fn-const-parity:"},
    });
    const gpu_fn_const_compile_step = b.step("gpu-fn-const-compile", "Compile function-constant 0-ULP parity test without touching GPU");
    gpu_fn_const_compile_step.dependOn(&b.addInstallArtifact(fn_const_parity_test, .{}).step);
    const gpu_fn_const_parity_step = b.step("gpu-fn-const-parity", "Run function-constant 0-ULP GPU parity and fail-closed proof (Tier 1 + Tier 2)");
    const run_fn_const_parity = b.addRunArtifact(fn_const_parity_test);
    run_fn_const_parity.has_side_effects = true;
    gpu_fn_const_parity_step.dependOn(&run_fn_const_parity.step);

    // Batched Tree/Linear Separate-KV Verify Sparse QSA Decode 0-ULP Parity Gate (M=2..8)
    const qsa_decode_tree_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qsa_decode_tree_parity.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_decode_tree_parity_test = addStrictTest(b, .{
        .name = "turbonax-qsa-decode-tree-parity",
        .root_module = qsa_decode_tree_mod,
        .filters = &.{"gpu-qsa-decode-tree-parity:"},
    });
    const gpu_qsa_decode_tree_compile_step = b.step("gpu-qsa-decode-tree-compile", "Compile batched tree QSA decode parity gate without touching GPU");
    gpu_qsa_decode_tree_compile_step.dependOn(&b.addInstallArtifact(qsa_decode_tree_parity_test, .{}).step);

    const gpu_qsa_decode_tree_parity_step = b.step("gpu-qsa-decode-tree-parity", "Run batched tree/linear separate-KV sparse QSA decode 0-ULP parity vs M=1 + live shader mutants");
    const run_qsa_decode_tree_parity = b.addRunArtifact(qsa_decode_tree_parity_test);
    run_qsa_decode_tree_parity.has_side_effects = true;
    gpu_qsa_decode_tree_parity_step.dependOn(&run_qsa_decode_tree_parity.step);

    // Unified QSA (Epic qwen4#208 Slice 3b: MergeGate + GateEpi + DenseVerifyCoop + PoolKWithTail + DirectKvPrep) 0-ULP Parity Gate
    const qsa_unified_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qsa_unified_parity_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_unified_parity_test = addStrictTest(b, .{
        .name = "turbonax-qsa-unified-parity",
        .root_module = qsa_unified_parity_mod,
        .filters = &.{"gpu-qsa-unified-parity:"},
    });
    const gpu_qsa_unified_compile_step = b.step("gpu-qsa-unified-compile", "Compile unified QSA 0-ULP parity gate without touching GPU");
    gpu_qsa_unified_compile_step.dependOn(&b.addInstallArtifact(qsa_unified_parity_test, .{}).step);

    const gpu_qsa_unified_parity_step = b.step("gpu-qsa-unified-parity", "Run unified QSA 0-ULP parity and Rule 1 row-invariance gate");
    const run_qsa_unified_parity = b.addRunArtifact(qsa_unified_parity_test);
    run_qsa_unified_parity.has_side_effects = true;
    gpu_qsa_unified_parity_step.dependOn(&run_qsa_unified_parity.step);

    // Family 3 Non-Finite Propagation Gate (`QsaPrefillNaxI8PairedCore`)
    const qsa_prefill_nonfinite_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qsa_prefill_nonfinite_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_prefill_nonfinite_test = addStrictTest(b, .{
        .name = "turbonax-qsa-prefill-nonfinite",
        .root_module = qsa_prefill_nonfinite_mod,
        .filters = &.{"gpu-qsa-prefill-nonfinite:"},
    });
    const gpu_qsa_prefill_nonfinite_compile_step = b.step("gpu-qsa-prefill-nonfinite-compile", "Compile Family 3 QSA prefill non-finite GPU test without touching GPU");
    gpu_qsa_prefill_nonfinite_compile_step.dependOn(&b.addInstallArtifact(qsa_prefill_nonfinite_test, .{}).step);
    const gpu_qsa_prefill_nonfinite_parity_step = b.step("gpu-qsa-prefill-nonfinite-parity", "Run Family 3 QSA prefill NaN/Inf propagation GPU test");
    const run_qsa_prefill_nonfinite = b.addRunArtifact(qsa_prefill_nonfinite_test);
    run_qsa_prefill_nonfinite.has_side_effects = true;
    gpu_qsa_prefill_nonfinite_parity_step.dependOn(&run_qsa_prefill_nonfinite.step);

    // The installed macOS's matmul2d cooperative-tensor map against groups/common/mpp.metal's rule
    const mpp_map_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_mpp_map_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "microbench_core", .module = mb_core_mod },
        },
    });
    mpp_map_mod.addAnonymousImport("mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });
    const mpp_map_test = addStrictTest(b, .{
        .name = "turbonax-mpp-map",
        .root_module = mpp_map_mod,
        .filters = &.{"gpu-mpp-map:"},
    });
    const gpu_mpp_map_compile_step = b.step("gpu-mpp-map-compile", "Compile the matmul2d cooperative-tensor map test without touching GPU");
    gpu_mpp_map_compile_step.dependOn(&b.addInstallArtifact(mpp_map_test, .{}).step);
    const gpu_mpp_map_parity_step = b.step("gpu-mpp-map-parity", "Check this macOS's matmul2d cooperative-tensor map (run once per macOS version)");
    const run_mpp_map = b.addRunArtifact(mpp_map_test);
    run_mpp_map.has_side_effects = true;
    gpu_mpp_map_parity_step.dependOn(&run_mpp_map.step);

    // 16-Way Split Radix QSA Select 0-ULP Parity, Auto-Routing & Live Shader Mutant Gate
    const qsa_split_select_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qsa_split_select_parity.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_split_select_parity_test = addStrictTest(b, .{
        .name = "turbonax-qsa-split-select-parity",
        .root_module = qsa_split_select_mod,
        .filters = &.{"gpu-qsa-split-select-parity:"},
    });
    const gpu_qsa_split_select_compile_step = b.step("gpu-qsa-split-select-compile", "Compile 16-way split QSA select parity gate without touching GPU");
    gpu_qsa_split_select_compile_step.dependOn(&b.addInstallArtifact(qsa_split_select_parity_test, .{}).step);

    const gpu_qsa_split_select_parity_step = b.step("gpu-qsa-split-select-parity", "Run 16-way split QSA select 0-ULP parity vs packed + auto-routing + 3 live shader mutants");
    const run_qsa_split_select_parity = b.addRunArtifact(qsa_split_select_parity_test);
    run_qsa_split_select_parity.has_side_effects = true;
    gpu_qsa_split_select_parity_step.dependOn(&run_qsa_split_select_parity.step);

    // oQ4e Decode GDN + Full Attention + LM Head KGDAG Reference Parity & Speed Gate
    const oq4e_gdn_attn_lm_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_oq4e_gdn_attn_lm_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const oq4e_gdn_attn_lm_parity_test = addStrictTest(b, .{
        .name = "turbonax-oq4e-gdn-attn-lm-parity",
        .root_module = oq4e_gdn_attn_lm_mod,
        .filters = &.{"gpu-oq4e-gdn-attn-lm-parity:"},
    });
    const oq4e_gdn_attn_lm_gate_test = addStrictTest(b, .{
        .name = "turbonax-oq4e-gdn-attn-lm-gate",
        .root_module = oq4e_gdn_attn_lm_mod,
        .filters = &.{"gpu-oq4e-gdn-attn-lm-gate:"},
    });
    const gpu_oq4e_gdn_attn_lm_compile_step = b.step("gpu-oq4e-gdn-attn-lm-compile", "Compile oQ4e GDN/Attn/LM-head GPU parity and speed gate");
    gpu_oq4e_gdn_attn_lm_compile_step.dependOn(&b.addInstallArtifact(oq4e_gdn_attn_lm_parity_test, .{}).step);
    gpu_oq4e_gdn_attn_lm_compile_step.dependOn(&b.addInstallArtifact(oq4e_gdn_attn_lm_gate_test, .{}).step);

    const gpu_oq4e_gdn_attn_lm_parity_step = b.step("gpu-oq4e-gdn-attn-lm-parity", "Run oQ4e GDN/Attn/LM-head 0-ULP GPU parity vs stock MLX 0.33.0 (1..16 rows)");
    const run_oq4e_gdn_attn_lm_parity = b.addRunArtifact(oq4e_gdn_attn_lm_parity_test);
    run_oq4e_gdn_attn_lm_parity.has_side_effects = true;
    gpu_oq4e_gdn_attn_lm_parity_step.dependOn(&run_oq4e_gdn_attn_lm_parity.step);

    const gpu_oq4e_gdn_attn_lm_gate_step = b.step("gpu-oq4e-gdn-attn-lm-gate", "Run oQ4e GDN/Attn/LM-head M5 Ultra A/B/B/A micro-speed gate (1..16 rows)");
    const run_oq4e_gdn_attn_lm_gate = b.addRunArtifact(oq4e_gdn_attn_lm_gate_test);
    run_oq4e_gdn_attn_lm_gate.has_side_effects = true;
    gpu_oq4e_gdn_attn_lm_gate_step.dependOn(&run_oq4e_gdn_attn_lm_gate.step);

    // GDN 1-Dispatch 128-TG Split-DV Grid Parity, Mutant & Paired Speed Gate (Issue #128 Item 1)
    const gdn_1disp_grid_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_gdn_1disp_grid_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
        },
    });
    const gdn_1disp_grid_parity_test = addStrictTest(b, .{
        .name = "turbonax-gdn-1disp-grid-parity",
        .root_module = gdn_1disp_grid_mod,
        .filters = &.{"gpu-gdn-1disp-grid-parity:"},
    });
    const gdn_1disp_grid_gate_test = addStrictTest(b, .{
        .name = "turbonax-gdn-1disp-grid-gate",
        .root_module = gdn_1disp_grid_mod,
        .filters = &.{"gpu-gdn-1disp-grid-gate:"},
    });
    const gpu_gdn_1disp_grid_compile_step = b.step("gpu-gdn-1disp-grid-compile", "Compile GDN 128-TG split-DV parity and paired speed gate");
    gpu_gdn_1disp_grid_compile_step.dependOn(&b.addInstallArtifact(gdn_1disp_grid_parity_test, .{}).step);
    gpu_gdn_1disp_grid_compile_step.dependOn(&b.addInstallArtifact(gdn_1disp_grid_gate_test, .{}).step);

    const gpu_gdn_1disp_grid_parity_step = b.step("gpu-gdn-1disp-grid-parity", "Run GDN 128-TG split-DV 0-ULP parity + readonly + GPU mutant for verify_1disp_split4");
    const run_gdn_1disp_grid_parity = b.addRunArtifact(gdn_1disp_grid_parity_test);
    run_gdn_1disp_grid_parity.has_side_effects = true;
    gpu_gdn_1disp_grid_parity_step.dependOn(&run_gdn_1disp_grid_parity.step);

    const gpu_gdn_1disp_grid_gate_step = b.step("gpu-gdn-1disp-grid-gate", "Run GDN 128-TG split-DV paired speed gate vs 16/32-TG 1-dispatch (-Dmicrobench)");
    const run_gdn_1disp_grid_gate = b.addRunArtifact(gdn_1disp_grid_gate_test);
    run_gdn_1disp_grid_gate.has_side_effects = true;
    gpu_gdn_1disp_grid_gate_step.dependOn(&run_gdn_1disp_grid_gate.step);

    // Unified GDN NormGate + Split-4 Step/Tree-Verify 0-ULP Parity & Row-Invariance Gate (qwen4#208 Slice 3a)
    const gdn_unified_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_gdn_unified_parity_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
        },
    });
    const gdn_unified_parity_test = addStrictTest(b, .{
        .name = "turbonax-gdn-unified-parity",
        .root_module = gdn_unified_parity_mod,
        .filters = &.{"gpu-gdn-unified-parity:"},
    });
    const gpu_gdn_unified_compile_step = b.step("gpu-gdn-unified-compile", "Compile unified GDN NormGate + Split-4 Step/Tree-Verify parity gate");
    gpu_gdn_unified_compile_step.dependOn(&b.addInstallArtifact(gdn_unified_parity_test, .{}).step);

    const gpu_gdn_unified_parity_step = b.step("gpu-gdn-unified-parity", "Run unified GDN NormGate + Split-4 Step/Tree-Verify 0-ULP parity and row-invariance gate");
    const run_gdn_unified_parity = b.addRunArtifact(gdn_unified_parity_test);
    run_gdn_unified_parity.has_side_effects = true;
    gpu_gdn_unified_parity_step.dependOn(&run_gdn_unified_parity.step);

    // Qwen4 Staging-Retirement Ports GPU Parity, Oracle & Core-Math Mutant Gate (8 functions + generic DET5)
    const staging_ports_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qwen4_staging_ports_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_quant", .module = quant_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "w8a8_block_f64", .module = w8a8_block_f64_mod },
        },
    });
    const staging_ports_parity_test = addStrictTest(b, .{
        .name = "turbonax-qwen4-staging-ports-parity",
        .root_module = staging_ports_gate_mod,
        .filters = &.{"gpu-qwen4-staging-ports-parity:"},
    });
    const gpu_staging_ports_compile_step = b.step("gpu-qwen4-staging-ports-compile", "Compile Qwen4 staging-retirement ports GPU parity, oracle, and mutant gate");
    const install_staging_ports_parity = b.addInstallArtifact(staging_ports_parity_test, .{});
    gpu_staging_ports_compile_step.dependOn(&install_staging_ports_parity.step);

    const gpu_staging_ports_parity_step = b.step("gpu-qwen4-staging-ports-parity", "Run Qwen4 staging-retirement ports GPU 0-ULP b07cbc0f v1 anchor + oracle parity, DET5 200k hash build, and 12 GPU mutants");
    const run_staging_ports_parity = b.addRunArtifact(staging_ports_parity_test);
    run_staging_ports_parity.has_side_effects = true;
    gpu_staging_ports_parity_step.dependOn(&run_staging_ports_parity.step);

    // oQ4e Verify Parity Gate (M=2..8 vs M=1, RED on old path)
    const oq4e_verify_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_oq4e_verify_parity_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const oq4e_verify_parity_test = addStrictTest(b, .{
        .name = "gpu-oq4e-verify-parity",
        .root_module = oq4e_verify_parity_mod,
    });
    const gpu_oq4e_verify_parity_compile_step = b.step("gpu-oq4e-verify-parity-compile", "Compile oQ4e M=2..8 verify parity GPU gate without running");
    gpu_oq4e_verify_parity_compile_step.dependOn(&oq4e_verify_parity_test.step);

    const gpu_oq4e_verify_parity_step = b.step("gpu-oq4e-verify-parity", "Run oQ4e M=2..8 vs M=1 GPU verify parity gate (RED on old path)");
    const run_oq4e_verify_parity = b.addRunArtifact(oq4e_verify_parity_test);
    run_oq4e_verify_parity.has_side_effects = true;
    gpu_oq4e_verify_parity_step.dependOn(&run_oq4e_verify_parity.step);

    // Focused Coop Stage-2 DET5 `hover` Guard & NaN Propagation GPU Parity Gate
    const moe_det5_hover_guard_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_moe_det5_hover_guard_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        },
    });
    const moe_det5_hover_guard_test = addStrictTest(b, .{
        .name = "turbonax-moe-det5-hover-guard-parity",
        .root_module = moe_det5_hover_guard_mod,
        .filters = &.{"gpu-moe-det5-hover-guard-parity:"},
    });
    const gpu_moe_det5_hover_guard_compile_step = b.step("gpu-moe-det5-hover-guard-compile", "Compile Coop Stage-2 DET5 hover guard & NaN propagation GPU parity gate");
    gpu_moe_det5_hover_guard_compile_step.dependOn(&moe_det5_hover_guard_test.step);

    const gpu_moe_det5_hover_guard_parity_step = b.step("gpu-moe-det5-hover-guard-parity", "Run Coop Stage-2 DET5 hover guard & NaN propagation GPU parity gate");
    const run_moe_det5_hover_guard_parity = b.addRunArtifact(moe_det5_hover_guard_test);
    run_moe_det5_hover_guard_parity.has_side_effects = true;
    gpu_moe_det5_hover_guard_parity_step.dependOn(&run_moe_det5_hover_guard_parity.step);

    // Package D: 29 legacy plugin rows (17 HC + 6 QSA + 6 MoE) 0-ULP parity, GPU mutants, & standard speed gate.
    const pkg_d_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_pkg_d_pack_plugin_rows_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_hc", .module = hc_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "sign_lut", .module = sign_lut_mod },
        },
    });
    pkg_d_gate_mod.addAnonymousImport("v1_hc_metal", .{ .root_source_file = b.path("src/qwen4/hc.metal") });
    pkg_d_gate_mod.addAnonymousImport("v1_qsa_metal", .{ .root_source_file = b.path("src/attention/qsa.metal") });
    pkg_d_gate_mod.addAnonymousImport("v1_hint8_moe_fused_metal", .{ .root_source_file = b.path("src/w8a8/hint8_moe_fused.metal") });
    pkg_d_gate_mod.addAnonymousImport("v1_hint4l_moe_metal", .{ .root_source_file = b.path("src/hint4l/moe.metal") });
    pkg_d_gate_mod.addAnonymousImport("v1_hint4l_moe_zig", .{ .root_source_file = b.path("src/hint4l/moe.zig") });
    pkg_d_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });

    const pkg_d_parity_test = addStrictTest(b, .{
        .name = "turbonax-pkg-d-parity",
        .root_module = pkg_d_gate_mod,
        .filters = &.{v2_filter orelse "gpu-pkg-d-parity:"},
    });
    const pkg_d_abba_test = addStrictTest(b, .{
        .name = "turbonax-pkg-d-abba",
        .root_module = pkg_d_gate_mod,
        .filters = &.{v2_filter orelse "gpu-pkg-d-abba:"},
    });
    const gpu_pkg_d_compile_step = b.step("gpu-pkg-d-compile", "Compile Package D 29-row GPU parity & speed gate binaries without running");
    gpu_pkg_d_compile_step.dependOn(&b.addInstallArtifact(pkg_d_parity_test, .{}).step);
    gpu_pkg_d_compile_step.dependOn(&b.addInstallArtifact(pkg_d_abba_test, .{}).step);

    const gpu_pkg_d_parity_step = b.step("gpu-pkg-d-parity", "Run Package D 29-row 0-ULP GPU parity & mutant suite");
    const run_pkg_d_parity = b.addRunArtifact(pkg_d_parity_test);
    run_pkg_d_parity.has_side_effects = true;
    gpu_pkg_d_parity_step.dependOn(&run_pkg_d_parity.step);

    const gpu_pkg_d_gate_step = b.step("gpu-pkg-d-gate", "Run Package D 29-row standard microbench GPU speed gate (-Dmicrobench=<dir>)");
    const run_pkg_d_abba = b.addRunArtifact(pkg_d_abba_test);
    run_pkg_d_abba.has_side_effects = true;
    gpu_pkg_d_gate_step.dependOn(&run_pkg_d_abba.step);

    // Package E F5a (`nax_int8` GEMV & MoE, 18 shipped graphs) GPU 0-ULP Parity, Mutants, & Standard Speed Gate
    const f5a_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_f5a_gemv_moe_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "v1_sign_lut", .module = sign_lut_mod },
        },
    });
    f5a_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });
    f5a_gate_mod.addAnonymousImport("v1_hint8_moe_metal", .{ .root_source_file = b.path("src/w8a8/hint8_moe.metal") });
    f5a_gate_mod.addAnonymousImport("v1_hint8_gemv_metal", .{ .root_source_file = b.path("src/w8a8/hint8_gemv.metal") });
    f5a_gate_mod.addAnonymousImport("v1_hint8_decode_metal", .{ .root_source_file = b.path("src/w8a8/hint8_decode.metal") });

    const f5a_parity_test = addStrictTest(b, .{
        .name = "turbonax-f5a-gemv-moe-parity",
        .root_module = f5a_gate_mod,
        .filters = &.{"gpu-f5a-parity:"},
    });
    const f5a_abba_test = addStrictTest(b, .{
        .name = "turbonax-f5a-gemv-moe-gate",
        .root_module = f5a_gate_mod,
        .filters = &.{"gpu-f5a-abba:"},
    });
    const gpu_f5a_compile_step = b.step("gpu-f5a-gemv-moe-compile", "Compile Package E F5a (nax_int8 GEMV & MoE) GPU parity and standard speed gate");
    gpu_f5a_compile_step.dependOn(&b.addInstallArtifact(f5a_parity_test, .{}).step);
    gpu_f5a_compile_step.dependOn(&b.addInstallArtifact(f5a_abba_test, .{}).step);

    const gpu_f5a_parity_step = b.step("gpu-f5a-gemv-moe-parity", "Run Package E F5a (nax_int8 GEMV & MoE) 18-graph 0-ULP parity + 7 GPU mutants");
    const run_f5a_parity = b.addRunArtifact(f5a_parity_test);
    run_f5a_parity.has_side_effects = true;
    gpu_f5a_parity_step.dependOn(&run_f5a_parity.step);

    const gpu_f5a_gate_step = b.step("gpu-f5a-gemv-moe-gate", "Run Package E F5a (nax_int8 GEMV & MoE) 13-row standard microbench speed gate vs verbatim v1");
    const run_f5a_abba = b.addRunArtifact(f5a_abba_test);
    run_f5a_abba.has_side_effects = true;
    gpu_f5a_gate_step.dependOn(&run_f5a_abba.step);

    // Package E F5b (`nax_int8` LM Head, 23 graphs) GPU 0-ULP Parity, Mutants, & Standard Speed Gate
    const f5b_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_f5b_lmhead_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        },
    });
    f5b_gate_mod.addAnonymousImport("v1_hint8_decode_metal", .{ .root_source_file = b.path("src/w8a8/hint8_decode.metal") });

    const f5b_parity_test = addStrictTest(b, .{
        .name = "turbonax-f5b-lmhead-parity",
        .root_module = f5b_gate_mod,
        .filters = &.{"gpu-f5b-parity:"},
    });
    const f5b_abba_test = addStrictTest(b, .{
        .name = "turbonax-f5b-lmhead-gate",
        .root_module = f5b_gate_mod,
        .filters = if (v2_filters.len > 0) v2_filters else &.{"gpu-f5b-abba:"},
    });
    const gpu_f5b_compile_step = b.step("gpu-f5b-lmhead-compile", "Compile Package E F5b (nax_int8 LM Head) GPU parity and standard speed gate");
    gpu_f5b_compile_step.dependOn(&b.addInstallArtifact(f5b_parity_test, .{}).step);
    gpu_f5b_compile_step.dependOn(&b.addInstallArtifact(f5b_abba_test, .{}).step);

    const gpu_f5b_parity_step = b.step("gpu-f5b-lmhead-parity", "Run Package E F5b (nax_int8 DeepSeek LM Head) 10-graph 0-ULP parity + 4 GPU mutants");
    const run_f5b_parity = b.addRunArtifact(f5b_parity_test);
    run_f5b_parity.has_side_effects = true;
    gpu_f5b_parity_step.dependOn(&run_f5b_parity.step);

    const gpu_f5b_gate_step = b.step("gpu-f5b-lmhead-gate", "Run Package E F5b (nax_int8 DeepSeek LM Head) standard microbench speed gate vs verbatim v1");
    const run_f5b_abba = b.addRunArtifact(f5b_abba_test);
    run_f5b_abba.has_side_effects = true;
    gpu_f5b_gate_step.dependOn(&run_f5b_abba.step);

    // Package C (`groups/gemm_gather/`) GPU 0-ULP Parity, f64 Oracle, GPU Mutants, & Standard Speed Gate
    const pkg_c_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_pkg_c_gemm_gather_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickmlx", .module = qmlx_mod },
            .{ .name = "turbonax_gemm_gather", .module = gemm_gather_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    pkg_c_gate_mod.addAnonymousImport("v1_kit_digests_txt", .{ .root_source_file = v1_kit_digests_path });
    pkg_c_gate_mod.addAnonymousImport("v1_fp4_scale_metal", .{ .root_source_file = v1_fp4_scale_path });
    pkg_c_gate_mod.addAnonymousImport("v1_steel_defines_h", .{ .root_source_file = v1_steel_defines_path });
    pkg_c_gate_mod.addAnonymousImport("v1_steel_type_traits_h", .{ .root_source_file = v1_steel_type_traits_path });
    pkg_c_gate_mod.addAnonymousImport("v1_steel_integral_constant_h", .{ .root_source_file = v1_steel_integral_constant_path });
    pkg_c_gate_mod.addAnonymousImport("v1_steel_nax_h", .{ .root_source_file = v1_steel_nax_path });
    pkg_c_gate_mod.addAnonymousImport("v1_mpp_metal", .{ .root_source_file = b.path("groups/common/mpp.metal") });

    const pkg_c_parity_test = addStrictTest(b, .{
        .name = "turbonax-pkg-c-parity",
        .root_module = pkg_c_gate_mod,
        .filters = &.{"gpu-pkg-c-parity:"},
    });
    const pkg_c_abba_test = addStrictTest(b, .{
        .name = "turbonax-pkg-c-gate",
        .root_module = pkg_c_gate_mod,
        .filters = &.{"gpu-pkg-c-gate:"},
    });
    const pkg_c_staged_mxfp4_test = addStrictTest(b, .{
        .name = "turbonax-pkg-c-staged-mxfp4-gate",
        .root_module = pkg_c_gate_mod,
        .filters = &.{"gpu-pkg-c-staged-mxfp4-gate:"},
    });
    const gpu_pkg_c_compile_step = b.step("gpu-pkg-c-compile", "Compile Package C (gemm_gather) GPU parity and standard speed gate");
    gpu_pkg_c_compile_step.dependOn(&b.addInstallArtifact(pkg_c_parity_test, .{}).step);
    gpu_pkg_c_compile_step.dependOn(&b.addInstallArtifact(pkg_c_abba_test, .{}).step);
    gpu_pkg_c_compile_step.dependOn(&b.addInstallArtifact(pkg_c_staged_mxfp4_test, .{}).step);

    const gpu_pkg_c_parity_step = b.step("gpu-pkg-c-parity", "Run Package C (gemm_gather) GPU 0-ULP parity + f64 oracle + 24 GPU mutants");
    const run_pkg_c_parity = b.addRunArtifact(pkg_c_parity_test);
    run_pkg_c_parity.has_side_effects = true;
    gpu_pkg_c_parity_step.dependOn(&run_pkg_c_parity.step);

    const gpu_pkg_c_gate_step = b.step("gpu-pkg-c-gate", "Run Package C (gemm_gather) standard microbench speed gate vs verbatim v1");
    const run_pkg_c_abba = b.addRunArtifact(pkg_c_abba_test);
    run_pkg_c_abba.has_side_effects = true;
    gpu_pkg_c_gate_step.dependOn(&run_pkg_c_abba.step);

    const gpu_pkg_c_staged_mxfp4_gate_step = b.step("gpu-pkg-c-staged-mxfp4-gate", "Run Package C DeepSeek staged mxfp4 k64 + wide_down k32 speed rows vs verbatim v1");
    const run_pkg_c_staged_mxfp4 = b.addRunArtifact(pkg_c_staged_mxfp4_test);
    run_pkg_c_staged_mxfp4.has_side_effects = true;
    gpu_pkg_c_staged_mxfp4_gate_step.dependOn(&run_pkg_c_staged_mxfp4.step);

    // Q2-G64 LM-Head & HINT8 Rerank Non-Finite Propagation Gate (#127)
    const q2_nonfinite_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_q2_lm_head_nonfinite_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        },
    });
    const q2_nonfinite_test = addStrictTest(b, .{
        .name = "turbonax-q2-nonfinite-parity",
        .root_module = q2_nonfinite_gate_mod,
        .filters = &.{v2_filter orelse "gpu-q2-nonfinite:"},
    });
    const gpu_q2_nonfinite_compile_step = b.step("gpu-q2-nonfinite-compile", "Compile Q2 LM-head non-finite propagation GPU gate without running");
    gpu_q2_nonfinite_compile_step.dependOn(&q2_nonfinite_test.step);

    const gpu_q2_nonfinite_parity_step = b.step("gpu-q2-nonfinite-parity", "Run Q2 LM-head non-finite propagation & revert-mutant GPU gate (#127)");
    const run_q2_nonfinite_parity = b.addRunArtifact(q2_nonfinite_test);
    run_q2_nonfinite_parity.has_side_effects = true;
    gpu_q2_nonfinite_parity_step.dependOn(&run_q2_nonfinite_parity.step);

    // Family 4 (Attention split-merge & softmax) GPU Non-Finite Propagation & Finite-Isolation Test
    const attn_nonfinite_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_attn_nonfinite_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_dflash2", .module = dflash2_mod },
        },
    });
    const attn_nonfinite_test = addStrictTest(b, .{
        .name = "turbonax-attn-nonfinite",
        .root_module = attn_nonfinite_mod,
    });
    const gpu_attn_nonfinite_compile_step = b.step("gpu-attn-nonfinite-compile", "Compile Family 4 attention split-merge & softmax GPU non-finite test");
    gpu_attn_nonfinite_compile_step.dependOn(&b.addInstallArtifact(attn_nonfinite_test, .{}).step);
    const gpu_attn_nonfinite_parity_step = b.step("gpu-attn-nonfinite-parity", "Run Family 4 attention split-merge & softmax GPU non-finite propagation test");
    const run_attn_nonfinite = b.addRunArtifact(attn_nonfinite_test);
    run_attn_nonfinite.has_side_effects = true;
    gpu_attn_nonfinite_parity_step.dependOn(&run_attn_nonfinite.step);

    // Family 5 (QSA Indexer ReLU) GPU Non-Finite Propagation & Finite-Isolation Test
    const qsa_relu_nonfinite_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qsa_relu_nonfinite_test.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
        },
    });
    const qsa_relu_nonfinite_test = addStrictTest(b, .{
        .name = "turbonax-qsa-relu-nonfinite",
        .root_module = qsa_relu_nonfinite_mod,
    });
    const gpu_qsa_relu_nonfinite_compile_step = b.step("gpu-qsa-relu-nonfinite-compile", "Compile Family 5 QSA indexer ReLU GPU non-finite test");
    gpu_qsa_relu_nonfinite_compile_step.dependOn(&b.addInstallArtifact(qsa_relu_nonfinite_test, .{}).step);
    const gpu_qsa_relu_nonfinite_parity_step = b.step("gpu-qsa-relu-nonfinite-parity", "Run Family 5 QSA indexer ReLU GPU non-finite propagation test");
    const run_qsa_relu_nonfinite = b.addRunArtifact(qsa_relu_nonfinite_test);
    run_qsa_relu_nonfinite.has_side_effects = true;
    gpu_qsa_relu_nonfinite_parity_step.dependOn(&run_qsa_relu_nonfinite.step);

    // Dense-prefill AttnPrefillQkvPrepKvBf16 + DFlash2 circular-ring kv_norm_rope 0-ULP parity & mutant gate
    const qkv_df2_ring_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qkv_df2_ring_parity.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_dflash2", .module = dflash2_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    const qkv_df2_ring_parity_test = addStrictTest(b, .{
        .name = "turbonax-qkv-df2-ring-parity",
        .root_module = qkv_df2_ring_parity_mod,
        .filters = &.{"gpu-qkv-df2-ring-parity:"},
    });
    const gpu_qkv_df2_ring_compile_step = b.step("gpu-qkv-df2-ring-compile", "Compile AttnPrefillQkvPrepKvBf16 + DFlash2 circular-ring kv_norm_rope GPU parity gate without running");
    gpu_qkv_df2_ring_compile_step.dependOn(&b.addInstallArtifact(qkv_df2_ring_parity_test, .{}).step);

    const gpu_qkv_df2_ring_parity_step = b.step("gpu-qkv-df2-ring-parity", "Run AttnPrefillQkvPrepKvBf16 + DFlash2 circular-ring kv_norm_rope 0-ULP GPU parity + 5 live shader mutants");
    const run_qkv_df2_ring_parity = b.addRunArtifact(qkv_df2_ring_parity_test);
    run_qkv_df2_ring_parity.has_side_effects = true;
    gpu_qkv_df2_ring_parity_step.dependOn(&run_qkv_df2_ring_parity.step);

    // Unified #128 Standard `-Dmicrobench` 19-Row Winners Speed Gate + Combined Parity/Compile Steps
    const speed_128_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_128_speed_gate.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_ops_host", .module = ops_host_mod },
            .{ .name = "turbonax_gdn", .module = gdn_mod },
            .{ .name = "turbonax_qsa", .module = qsa_mod },
            .{ .name = "turbonax_dflash2", .module = dflash2_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
        },
    });
    const speed_128_gate_test = addStrictTest(b, .{
        .name = "turbonax-128-speed-gate",
        .root_module = speed_128_gate_mod,
        .filters = &.{"gpu-128-speed-gate:"},
    });
    const install_128_gate = b.addInstallArtifact(speed_128_gate_test, .{});
    const gpu_128_gate_compile_step = b.step("gpu-128-gate-compile", "Compile only the unified #128 19-row winners -Dmicrobench speed gate binary");
    gpu_128_gate_compile_step.dependOn(&install_128_gate.step);

    const gpu_128_compile_step = b.step("gpu-128-compile", "Compile all #128 Part 1 winners GPU parity suites and the 19-row -Dmicrobench speed gate");
    gpu_128_compile_step.dependOn(&install_128_gate.step);
    gpu_128_compile_step.dependOn(&gdn_1disp_grid_parity_test.step);
    gpu_128_compile_step.dependOn(&oq4e_gdn_attn_lm_parity_test.step);
    gpu_128_compile_step.dependOn(&qkv_df2_ring_parity_test.step);

    const gpu_128_parity_step = b.step("gpu-128-parity", "Run all three #128 Part 1 winners GPU 0-ULP parity and live shader mutant suites");
    gpu_128_parity_step.dependOn(&run_gdn_1disp_grid_parity.step);
    gpu_128_parity_step.dependOn(&run_oq4e_gdn_attn_lm_parity.step);
    gpu_128_parity_step.dependOn(&run_qkv_df2_ring_parity.step);

    const gpu_128_gate_step = b.step("gpu-128-gate", "Run unified #128 19-row winners -Dmicrobench speed gate (enforcing <= 0.25% max loss)");
    const run_128_gate = b.addRunArtifact(speed_128_gate_test);
    run_128_gate.has_side_effects = true;
    gpu_128_gate_step.dependOn(&run_128_gate.step);

    // Attach canonical `microbench_core` (or fail-closed stub when `-Dmicrobench` is omitted)
    // to every GPU gate test module so all speed gates share one timer interface.
    for ([_]*std.Build.Module{
        pr1_gate_mod,
        hc_affine_q8g64_gate_mod,
        hc_affine_prefill_gate_mod,
        nax_bf16_moe_prefill_gate_mod,
        quant_gate_mod,
        hint8_convert_gate_mod,
        bf16_lmhead_gate_mod,
        generic_gemv_parity_mod,
        prefill_shared_attn_gate_mod,
        pr14_gate_mod,
        pr15_gate_mod,
        hybrid_moe_gate_mod,
        moe_inline_s1_gate_mod,
        moe_inline_s2_gate_mod,
        moe_inline_crossover_gate_mod,
        nax_bf16_affine_gate_mod,
        bf16_moe_det_gate_mod,
        oq4e_moe_decode_gate_mod,
        splitk_w8a16_gate_mod,
        qsa_1m_gate_mod,
        qsa_decode_batched_mod,
        qsa_decode_tree_mod,
        oq4e_gdn_attn_lm_mod,
        gdn_1disp_grid_mod,
        oq4e_verify_parity_mod,
        pkg_d_gate_mod,
        f5a_gate_mod,
        f5b_gate_mod,
        pkg_c_gate_mod,
        f3_quant_gate_mod,
        q2_nonfinite_gate_mod,
        qkv_df2_ring_parity_mod,
        speed_128_gate_mod,
        ple_ext_gate_mod,
    }) |gate_mod| {
        gate_mod.addImport("microbench_core", mb_core_mod);
    }

    // Host-only contract-vs-MSL/ticket verification for every hand-written reference launch in tests/
    // (runs on CPU in `zig build test` and `zig build v2-test`, catching dtype/aliasing/ticket bugs before GPU runs).
    inline for (.{
        .{ "turbonax-prefill-shared-attn-host-test", prefill_shared_attn_gate_mod },
        .{ "turbonax-oq4e-moe-decode-host-test", oq4e_moe_decode_gate_mod },
        .{ "turbonax-nax-bf16-affine-host-test", nax_bf16_affine_gate_mod },
        .{ "turbonax-bf16-moe-det-host-test", bf16_moe_det_gate_mod },
        .{ "turbonax-nax-bf16-moe-prefill-host-test", nax_bf16_moe_prefill_gate_mod },
        .{ "turbonax-mpp-map-host-test", mpp_map_mod },
    }) |entry| {
        const ref_host_test = addStrictTest(b, .{
            .name = entry[0],
            .root_module = entry[1],
            .filters = &.{"host:"},
        });
        const run_ref_host = b.addRunArtifact(ref_host_test);
        v2_step.dependOn(&run_ref_host.step);
        step.dependOn(&run_ref_host.step);
    }

    // ── Existing v1 MLX GPU Suite (untouched) ─────────────────────────────────
    legacy_suite: {
        const suite_step = b.step("suite", "Run the GPU suite (src/tests.zig) over the pinned kit: -Dsuite -Dmlx-lib=<dir with libmlx, libmlxc; its ../.version>");
        const check_step = b.step("suite-check", "Compile the GPU suite over the pinned kit, no binary and no MLX: -Dsuite");
        const opts: SuiteOptions = .{
            .target = target,
            .optimize = optimize,
        };
        const mlx_lib = b.option([]const u8, "mlx-lib", "The directory holding libmlx.dylib and libmlxc.dylib, with the MLX build stamp at ../.version");
        const only = b.option([]const u8, "suite-filter", "Build and run only the suite tests whose names hold this text");
        const filters: []const []const u8 = if (only) |f| b.dupeStrings(&.{f}) else &.{};
        if (!fetch) {
            const fail = b.addFail("the suite steps build over the pinned kit, which only -Dsuite fetches");
            suite_step.dependOn(&fail.step);
            check_step.dependOn(&fail.step);
            break :legacy_suite;
        }
        const check_root = suiteOf(b, b, opts) orelse break :legacy_suite;
        check_step.dependOn(&b.addTest(.{ .name = "turbonax-suite-check", .root_module = check_root, .filters = filters }).step);

        const lib = mlx_lib orelse {
            suite_step.dependOn(&b.addFail("zig build suite needs -Dmlx-lib=<dir with libmlx and libmlxc>").step);
            break :legacy_suite;
        };
        const kit = b.dependencyLazy("mlx_serve_kit", .{}) catch break :legacy_suite;
        if (mlxStampRefusal(b, kit, lib)) |why| {
            suite_step.dependOn(&b.addFail(why).step);
            break :legacy_suite;
        }
        const root = suiteOf(b, b, opts) orelse break :legacy_suite;
        root.addLibraryPath(.{ .cwd_relative = lib });
        root.addRPath(.{ .cwd_relative = lib });
        root.linkSystemLibrary("mlxc", .{});
        root.linkSystemLibrary("mlx", .{});
        for ([_][]const u8{ "CoreFoundation", "IOKit", "Metal", "Foundation" }) |f| root.linkFramework(f, .{});
        const run = b.addRunArtifact(b.addTest(.{ .name = "turbonax-suite", .root_module = root, .filters = filters }));
        run.has_side_effects = true;
        suite_step.dependOn(&run.step);
    }

    // Aggregate compile step covering EVERY GPU gate, parity, speed, and test binary registered
    // in build.zig. Runs at the very end of `build()` over all `gpu-*` top-level steps with zero
    // exclusions: extracts the underlying `Compile` step from every `Compile`, `InstallArtifact`,
    // or `Run` producer, fails closed if any `gpu-*` step hides behind `addFail` or has no compile
    // artifact, and includes an unfiltered compile of `pr1_gate_mod` so every sub-gate test block
    // (`router-sort`, `pr8`..`pr13`) is type-checked.
    const pr1_all_gates_compile = addStrictTest(b, .{
        .name = "turbonax-pr1-all-gates-compile",
        .root_module = pr1_gate_mod,
    });
    const gpu_gates_compile_step = b.step(
        "gpu-gates-compile",
        "Compile every GPU gate, parity, speed, and test binary registered in build.zig (offline)",
    );
    var seen_gpu_compiles = std.AutoHashMap(*std.Build.Step, void).init(b.allocator);
    seen_gpu_compiles.put(&pr1_all_gates_compile.step, {}) catch @panic("OOM");
    gpu_gates_compile_step.dependOn(&pr1_all_gates_compile.step);
    for (b.top_level_steps.values()) |tls| {
        const name = tls.step.name;
        if (!std.mem.startsWith(u8, name, "gpu-")) continue;
        if (std.mem.eql(u8, name, "gpu-gates-compile")) continue;
        const found = collectGpuStepCompiles(b, gpu_gates_compile_step, &seen_gpu_compiles, name, &tls.step);
        if (found.compiles == 0 and !found.failed) {
            gpu_gates_compile_step.dependOn(&b.addFail(b.fmt(
                "gpu-gates-compile: top-level step '{s}' has no Compile dependency",
                .{name},
            )).step);
        }
    }
}

fn collectGpuStepCompiles(
    b: *std.Build,
    target_step: *std.Build.Step,
    seen: *std.AutoHashMap(*std.Build.Step, void),
    root_name: []const u8,
    step: *std.Build.Step,
) struct { compiles: usize, failed: bool } {
    var compiles: usize = 0;
    var failed = false;
    for (step.dependencies.items) |dep| {
        switch (dep.tag) {
            .compile => {
                compiles += 1;
                const gop = seen.getOrPut(dep) catch @panic("OOM");
                if (!gop.found_existing) target_step.dependOn(dep);
            },
            .install_artifact => {
                const ia = dep.cast(std.Build.Step.InstallArtifact).?;
                const cs = &ia.artifact.step;
                compiles += 1;
                const gop = seen.getOrPut(cs) catch @panic("OOM");
                if (!gop.found_existing) target_step.dependOn(cs);
            },
            .run => {
                const run = dep.cast(std.Build.Step.Run).?;
                if (run.producer) |prod| {
                    const cs = &prod.step;
                    compiles += 1;
                    const gop = seen.getOrPut(cs) catch @panic("OOM");
                    if (!gop.found_existing) target_step.dependOn(cs);
                }
            },
            .fail => {
                failed = true;
                target_step.dependOn(&b.addFail(b.fmt(
                    "gpu-gates-compile: top-level step '{s}' depends on a Fail step",
                    .{root_name},
                )).step);
            },
            .top_level => {
                const sub = collectGpuStepCompiles(b, target_step, seen, root_name, dep);
                compiles += sub.compiles;
                failed = failed or sub.failed;
            },
            else => {},
        }
    }
    return .{ .compiles = compiles, .failed = failed };
}

pub const SuiteOptions = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
};

pub fn suiteModule(b: *std.Build, turbonax_dep: *std.Build.Dependency, opts: SuiteOptions) ?*std.Build.Module {
    return suiteOf(b, turbonax_dep.builder, opts);
}

fn suiteOf(b: *std.Build, owner: *std.Build, opts: SuiteOptions) ?*std.Build.Module {
    const kit_build = owner.lazyImport(@This(), "mlx_serve_kit") orelse return null;
    const kit = owner.dependencyLazy("mlx_serve_kit", .{}) catch return null;
    const suite_sign_lut_mod = b.createModule(.{
        .root_source_file = owner.path("groups/common/sign_lut.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const suite_hint8_format_mod = b.createModule(.{
        .root_source_file = owner.path("groups/quant/src/hint8_format.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
    });
    const suite_w8a8_block_f64_mod = b.createModule(.{
        .root_source_file = owner.path("tests/ref/w8a8_block_f64.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{.{ .name = "hint8_format", .module = suite_hint8_format_mod }},
    });
    const suite_retrofit_mod = b.createModule(.{
        .root_source_file = owner.path("tests/ref/retrofit.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{
            .{ .name = "hint8_format", .module = suite_hint8_format_mod },
            .{ .name = "w8a8_block_f64", .module = suite_w8a8_block_f64_mod },
        },
    });
    const suite_f5a_rules_mod = b.createModule(.{
        .root_source_file = owner.path("groups/nax_int8/src/f5a_rules.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{.{ .name = "hint8_format", .module = suite_hint8_format_mod }},
    });
    const suite_f3_rules_mod = b.createModule(.{
        .root_source_file = owner.path("groups/quant/src/f3_rules.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .imports = &.{.{ .name = "hint8_format", .module = suite_hint8_format_mod }},
    });
    const nax = b.createModule(.{
        .root_source_file = owner.path("src/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sign_lut", .module = suite_sign_lut_mod },
            .{ .name = "w8a8_block_f64", .module = suite_w8a8_block_f64_mod },
            .{ .name = "retrofit", .module = suite_retrofit_mod },
            .{ .name = "f5a_rules", .module = suite_f5a_rules_mod },
            .{ .name = "f3_rules", .module = suite_f3_rules_mod },
        },
    });
    nax.addAnonymousImport("mpp_metal", .{ .root_source_file = owner.path("groups/common/mpp.metal") });
    _ = kit_build.kitModule(b, kit, opts.target, opts.optimize, nax);
    return b.createModule(.{
        .root_source_file = owner.path("src/tests.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "turbonax", .module = nax }},
    });
}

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

const MICROBENCH_PINNED_FILES = [_]struct { name: []const u8, sha256: [64]u8 }{
    // Pinned to `llm-test-infra` `b0500edb` (#85, PairedGate).
    .{ .name = "core.zig", .sha256 = "c4eb6c600cc0ca28ca69b84b53221bbce321fef56a8f3ca4305c71f0b31398ec".* },
    .{ .name = "gputime.zig", .sha256 = "298b0a49c659761041c9e207cc6bcf299718457aad68cd6301387ab398e18d81".* },
    .{ .name = "pipeinfo_core.zig", .sha256 = "9ce42f42d19d875032d125f7d18ccced6c8e36ca09931daf948b8064723d1e76".* },
};

fn microbenchPinRefusal(b: *std.Build, mb_dir: []const u8) ?[]const u8 {
    const io = b.graph.io;
    for (MICROBENCH_PINNED_FILES) |entry| {
        const full_path = b.pathJoin(&.{ mb_dir, entry.name });
        b.dependOnFileContents(.{ .cwd_relative = full_path });
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, full_path, b.allocator, .limited(4 * 1024 * 1024)) catch |e|
            return b.fmt("-Dmicrobench={s}: cannot read pinned file {s}: {t}", .{ mb_dir, entry.name, e });
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        const got_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &got_hex, &entry.sha256)) {
            return b.fmt("-Dmicrobench={s}: SHA-256 mismatch for {s}: got {s}, expected {s}", .{
                mb_dir, entry.name, &got_hex, &entry.sha256,
            });
        }
    }
    return null;
}
