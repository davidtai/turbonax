// SPDX-License-Identifier: Apache-2.0
//! TurboNAX v2 — Pure Quicksilver Composable Kernel Groups & Zero-Overhead DAG Fusions.
//!
//! Zero MLX dependency. Zero `mlx_serve_kit`. Built directly on Quicksilver's runtime,
//! CBC `op_contract`, `quickformats`, and `quickgroup_fusion` DAG compiler.
//!
//! Organized generic-first with strict Standard BF16 vs. Fast 8-bit separation (57 graphs):
//! - `turbonax_nax_bf16` (`groups/nax_bf16/`): 14 Standard BF16 NAX composable graphs
//! - `turbonax_nax_int8` (`groups/nax_int8/`): 21 Fast 8-bit NAX composable graphs
//! - `turbonax_attn` (`groups/attn/`): 9 generic attention graphs (7 BF16 + 2 INT8)
//! - `turbonax_qwen4` (`groups/qwen4/`): 13 Qwen4 model graphs (`shared/bf16/int8`)
//!
//! Steps:
//! - `zig build test`: host unit tests (all 57 comptime DAGs, CBC contracts, 57/57 AIR lint, 4 f64 oracles, pack, tune)
//! - `zig build gpu-test`: live Apple10 GPU `f64` parity tests (`-Dfilter=<text>`)
//! - `zig build gpu-bench`: warmed-up paired interleaved A/B GPU speed tests (`-Dfilter=<text>`)

const std = @import("std");

const all_kernel_units = [_][]const u8{
    // Generic Standard BF16 NAX
    "groups/nax_bf16/kernels/nax_bf16_matmul_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_narrow_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_moe_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_q4_row_invariant_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_sigtab_gates_core.qkh.hpp",
    "groups/nax_bf16/kernels/nax_bf16_mlx_affine_loaders.qkh.hpp",
    // Generic Fast 8-bit NAX
    "groups/nax_int8/kernels/nax_int8_luts.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_matmul_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_gemv_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_moe_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_hint4l_unpack_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_moe_router_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_moe_det_i32_core.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_k_fold_hooks.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_hint_loaders.qkh.hpp",
    "groups/nax_int8/kernels/nax_int8_epilogues.qkh.hpp",
    // Generic Attention (BF16 vs. INT8)
    "groups/attn/kernels/bf16/qsa.qkh.hpp",
    "groups/attn/kernels/bf16/qsa_served.qkh.hpp",
    "groups/attn/kernels/bf16/qsa_pooled_decode.qkh.hpp",
    "groups/attn/kernels/int8/int8_attn.qkh.hpp",
    // Model-Specific: Qwen4 (shared / bf16 / int8)
    "groups/qwen4/kernels/shared/gdn_chunk.qkh.hpp",
    "groups/qwen4/kernels/shared/hc.qkh.hpp",
    "groups/qwen4/kernels/shared/ple.qkh.hpp",
    "groups/qwen4/kernels/bf16/qwen4_bf16_epilogues.qkh.hpp",
    "groups/qwen4/kernels/int8/qwen4_int8_epilogues.qkh.hpp",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const precompile_metal = b.option(
        bool,
        "precompile-metal",
        "Pass through to Quicksilver's AOT Metal shader precompiler (default: false for JIT/fast local dev, true on CI with Metal toolchain)",
    ) orelse false;
    const only = b.option([]const u8, "filter", "Run only tests whose names contain this text");
    const filters: []const []const u8 = if (only) |f| b.dupeStrings(&.{f}) else &.{};

    const qs_dep = b.dependency("quicksilver", .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = precompile_metal,
    });
    const qs_mod = qs_dep.module("quicksilver");
    const fusion_mod = qs_dep.module("quickgroup_fusion");

    // Host graph-catalog modules for the build-time DAG -> Metal 4.0 shader generator (57 shaders).
    const host_target = b.graph.host;
    const qs_host_dep = b.dependency("quicksilver", .{
        .target = host_target,
        .optimize = .ReleaseFast,
        .@"precompile-metal" = false,
    });
    const fusion_host_mod = qs_host_dep.module("quickgroup_fusion");

    const mkHostGraphs = struct {
        fn make(builder: *std.Build, path: []const u8, ht: std.Build.ResolvedTarget, fm: *std.Build.Module) *std.Build.Module {
            return builder.createModule(.{
                .root_source_file = builder.path(path),
                .target = ht,
                .optimize = .ReleaseFast,
                .imports = &.{.{ .name = "quickgroup_fusion", .module = fm }},
            });
        }
    }.make;

    const fusion_gen_exe = b.addExecutable(.{
        .name = "turbonax-fusion-gen",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_fusion_gen.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "quickgroup_fusion", .module = fusion_host_mod },
                .{ .name = "nax_bf16_graphs", .module = mkHostGraphs(b, "groups/nax_bf16/src/graphs.zig", host_target, fusion_host_mod) },
                .{ .name = "nax_int8_graphs", .module = mkHostGraphs(b, "groups/nax_int8/src/graphs.zig", host_target, fusion_host_mod) },
                .{ .name = "attn_graphs", .module = mkHostGraphs(b, "groups/attn/src/graphs.zig", host_target, fusion_host_mod) },
                .{ .name = "qwen4_graphs", .module = mkHostGraphs(b, "groups/qwen4/src/graphs.zig", host_target, fusion_host_mod) },
            },
        }),
    });

    const gen_cmd = b.addRunArtifact(fusion_gen_exe);
    gen_cmd.setName("turbonax-fusion-gen");
    const gen_out_dir = gen_cmd.addOutputDirectoryArg("turbonax_fusion_generated");
    gen_cmd.addFileArg(qs_dep.path("packages/groups/common/include/qs_kernel.h"));
    for (all_kernel_units) |rel| gen_cmd.addFileArg(b.path(rel));

    const fusion_gen_mod = b.createModule(.{
        .root_source_file = gen_out_dir.path(b, "turbonax_fusion_generated.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
        },
    });

    const group_imports = [_]std.Build.Module.Import{
        .{ .name = "quicksilver", .module = qs_mod },
        .{ .name = "quickgroup_fusion", .module = fusion_mod },
        .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
    };

    const nax_bf16_mod = b.addModule("turbonax_nax_bf16", .{
        .root_source_file = b.path("groups/nax_bf16/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &group_imports,
    });
    const nax_int8_mod = b.addModule("turbonax_nax_int8", .{
        .root_source_file = b.path("groups/nax_int8/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &group_imports,
    });
    const attn_mod = b.addModule("turbonax_attn", .{
        .root_source_file = b.path("groups/attn/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &group_imports,
    });
    const qwen4_mod = b.addModule("turbonax_qwen4", .{
        .root_source_file = b.path("groups/qwen4/src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &group_imports,
    });

    const turbonax_mod = b.addModule("turbonax", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quickgroup_fusion", .module = fusion_mod },
            .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
            .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
            .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
            .{ .name = "turbonax_attn", .module = attn_mod },
            .{ .name = "turbonax_qwen4", .module = qwen4_mod },
        },
    });

    // Host test step (0 Metal device calls — safe on headless CI).
    const test_step = b.step("test", "Run TurboNAX v2 host unit tests (all comptime DAGs, CBC contracts, 4 f64 oracles, pack, tune)");

    const group_tests = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "turbonax-nax-bf16-test", .path = "groups/nax_bf16/src/root.zig" },
        .{ .name = "turbonax-nax-int8-test", .path = "groups/nax_int8/src/root.zig" },
        .{ .name = "turbonax-attn-test", .path = "groups/attn/src/root.zig" },
        .{ .name = "turbonax-qwen4-test", .path = "groups/qwen4/src/root.zig" },
    };
    for (group_tests) |gt| {
        const t = b.addTest(.{
            .name = gt.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(gt.path),
                .target = target,
                .optimize = optimize,
                .imports = &group_imports,
            }),
            .filters = filters,
        });
        test_step.dependOn(&b.addRunArtifact(t).step);
    }

    const root_host_tests = b.addTest(.{
        .name = "turbonax-root-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicksilver", .module = qs_mod },
                .{ .name = "quickgroup_fusion", .module = fusion_mod },
                .{ .name = "turbonax_fusion_generated", .module = fusion_gen_mod },
                .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
                .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
                .{ .name = "turbonax_attn", .module = attn_mod },
                .{ .name = "turbonax_qwen4", .module = qwen4_mod },
            },
        }),
        .filters = filters,
    });
    const run_root_tests = b.addRunArtifact(root_host_tests);
    run_root_tests.setCwd(b.path("."));
    test_step.dependOn(&run_root_tests.step);

    for ([_][]const u8{ "tune", "host", "dispatch_env", "pack_test" }) |name| {
        const libc = std.mem.eql(u8, name, "pack_test");
        const t = b.addTest(.{
            .name = name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(b.fmt("src/{s}.zig", .{name})),
                .target = target,
                .optimize = optimize,
                .link_libc = libc,
            }),
            .filters = filters,
        });
        const run = b.addRunArtifact(t);
        run.setCwd(b.path("."));
        test_step.dependOn(&run.step);
    }

    for ([_][]const u8{ "w8a8_block_f64", "hint8_gemv_f64", "nax_attention_f64", "lane_attn_f64" }) |name| {
        const t = b.addTest(.{
            .name = name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(b.fmt("src/oracles/{s}.zig", .{name})),
                .target = target,
                .optimize = optimize,
            }),
            .filters = filters,
        });
        test_step.dependOn(&b.addRunArtifact(t).step);
    }

    const hook_audit_test = b.addTest(.{
        .name = "turbonax-composable-hook-audit",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/composable_hook_audit.zig"),
            .target = host_target,
            .optimize = optimize,
        }),
        .filters = filters,
    });
    const run_hook_audit = b.addRunArtifact(hook_audit_test);
    run_hook_audit.setCwd(b.path("."));
    test_step.dependOn(&run_hook_audit.step);

    // Metal 4.0 AIR zero-overhead proof tool (dag == direct + mutant caught).
    const air_check_unit_tests = b.addTest(.{
        .name = "turbonax-air-check-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_air_check.zig"),
            .target = host_target,
            .optimize = optimize,
        }),
        .filters = filters,
    });
    test_step.dependOn(&b.addRunArtifact(air_check_unit_tests).step);

    const air_check_exe = b.addExecutable(.{
        .name = "turbonax-air-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/turbonax_air_check.zig"),
            .target = host_target,
            .optimize = .ReleaseFast,
        }),
    });
    const run_air_check = b.addRunArtifact(air_check_exe);
    run_air_check.setName("turbonax-air-check");
    run_air_check.addDirectoryArg(gen_out_dir);
    _ = run_air_check.addOutputFileArg("turbonax_air_check.ok");
    const air_check_step = b.step("air-check", "Prove byte-for-byte Metal 4.0 AIR zero-overhead (dag == direct + mutant caught) for TurboNAX v2");
    air_check_step.dependOn(&run_air_check.step);
    test_step.dependOn(&run_air_check.step);

    const gpu_imports = [_]std.Build.Module.Import{
        .{ .name = "quicksilver", .module = qs_mod },
        .{ .name = "turbonax", .module = turbonax_mod },
        .{ .name = "turbonax_nax_bf16", .module = nax_bf16_mod },
        .{ .name = "turbonax_nax_int8", .module = nax_int8_mod },
        .{ .name = "turbonax_attn", .module = attn_mod },
        .{ .name = "turbonax_qwen4", .module = qwen4_mod },
    };

    // Live Apple10 GPU f64 parity test suite (100% coverage across all 57/57 graphs).
    const gpu_test_step = b.step("gpu-test", "Run live Apple10 GPU f64 parity tests across all 57/57 composable TurboNAX v2 DAG fusions");
    const gpu_test_compile_step = b.step("gpu-test-compile", "Compile-check gpu-test binaries without touching GPU");
    const gpu_parity_suites = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "turbonax-gpu-parity", .path = "tests/gpu_parity_tests.zig" },
        .{ .name = "turbonax-gpu-parity-extra", .path = "tests/gpu_parity_extra_tests.zig" },
        .{ .name = "turbonax-gpu-parity-100pct", .path = "tests/gpu_parity_100pct_variants.zig" },
    };
    for (gpu_parity_suites) |suite| {
        const mod = b.createModule(.{
            .root_source_file = b.path(suite.path),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &gpu_imports,
        });
        const t = b.addTest(.{
            .name = suite.name,
            .root_module = mod,
            .filters = filters,
        });
        gpu_test_compile_step.dependOn(&t.step);
        const run = b.addRunArtifact(t);
        run.has_side_effects = true;
        gpu_test_step.dependOn(&run.step);
    }

    // Fail-closed 2.x KGDAG vs 1.x hand-written Metal equivalence + paired A/B/B/A no-regression gate.
    const gpu_ab_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_v1_vs_v2_ab_gate.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &gpu_imports,
    });
    const gpu_ab_gate = b.addTest(.{
        .name = "turbonax-gpu-v1-vs-v2-ab-gate",
        .root_module = gpu_ab_gate_mod,
        .filters = filters,
    });
    const run_gpu_ab_gate = b.addRunArtifact(gpu_ab_gate);
    run_gpu_ab_gate.has_side_effects = true;
    const gpu_ab_gate_step = b.step("gpu-ab-gate", "Run live 2.x KGDAG vs 1.x hand-written equivalence + fail-closed paired A/B/B/A no-regression gate");
    gpu_ab_gate_step.dependOn(&run_gpu_ab_gate.step);
    const gpu_ab_compile_step = b.step("gpu-ab-compile", "Compile-check gpu-ab-gate without running GPU tests");
    gpu_ab_compile_step.dependOn(&gpu_ab_gate.step);

    // Deterministic BF16/Q4_G64 MoE DET_I32=2 scatter 20x repeatability + paired A/B/B/A speed gate.
    const det_gate_imports = gpu_imports ++ [_]std.Build.Module.Import{
        .{ .name = "quickgroup_fusion", .module = fusion_mod },
    };
    const gpu_bf16_moe_det_parity_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_bf16_moe_det_gate.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &det_gate_imports,
    });
    const gpu_bf16_moe_det_gate_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_bf16_moe_det_gate.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &det_gate_imports,
    });
    const gpu_bf16_moe_det_parity = b.addTest(.{
        .name = "turbonax-bf16-moe-det-parity",
        .root_module = gpu_bf16_moe_det_parity_mod,
        .filters = &.{"gpu-bf16-moe-det-parity:"},
    });
    const gpu_bf16_moe_det_gate = b.addTest(.{
        .name = "turbonax-bf16-moe-det-gate",
        .root_module = gpu_bf16_moe_det_gate_mod,
        .filters = &.{"gpu-bf16-moe-det-gate:"},
    });
    const gpu_bf16_moe_det_compile_step = b.step("gpu-bf16-moe-det-compile", "Compile deterministic BF16/Q4_G64 MoE scatter 20x repeatability & speed gate");
    gpu_bf16_moe_det_compile_step.dependOn(&gpu_bf16_moe_det_parity.step);
    gpu_bf16_moe_det_compile_step.dependOn(&gpu_bf16_moe_det_gate.step);

    const run_bf16_moe_det_parity = b.addRunArtifact(gpu_bf16_moe_det_parity);
    run_bf16_moe_det_parity.has_side_effects = true;
    const gpu_bf16_moe_det_parity_step = b.step("gpu-bf16-moe-det-parity", "Run deterministic BF16/Q4_G64 MoE scatter overflow + 20x repeatability at M=2600 & M=17725 (no timing)");
    gpu_bf16_moe_det_parity_step.dependOn(&run_bf16_moe_det_parity.step);

    const run_bf16_moe_det_gate = b.addRunArtifact(gpu_bf16_moe_det_gate);
    run_bf16_moe_det_gate.has_side_effects = true;
    const gpu_bf16_moe_det_gate_step = b.step("gpu-bf16-moe-det-gate", "Run deterministic BF16/Q4_G64 MoE scatter 20x repeatability + positive control + paired A/B/B/A speed at M=2600 & M=17725");
    gpu_bf16_moe_det_gate_step.dependOn(&run_bf16_moe_det_gate.step);

    // Complete Qwen4 hot-graph paired A/B/B/A gate + HcMix vs v1 small-M NAX cost + 116-graph accounting.
    const gpu_qwen4_hot_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_qwen4_hot_abba_gate.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &gpu_imports,
    });
    const gpu_qwen4_hot = b.addTest(.{
        .name = "turbonax-gpu-qwen4-hot-abba-gate",
        .root_module = gpu_qwen4_hot_mod,
        .filters = filters,
    });
    const run_gpu_qwen4_hot = b.addRunArtifact(gpu_qwen4_hot);
    run_gpu_qwen4_hot.has_side_effects = true;
    const gpu_qwen4_hot_step = b.step("gpu-qwen4-hot-gate", "Run complete Qwen4 hot-graph v2-vs-v1 A/B/B/A gate + HcMix vs v1 small-M NAX cost (Apple10)");
    gpu_qwen4_hot_step.dependOn(&run_gpu_qwen4_hot.step);
    const gpu_qwen4_hot_compile = b.step("gpu-qwen4-hot-compile", "Compile-check gpu-qwen4-hot-gate without running GPU timing");
    gpu_qwen4_hot_compile.dependOn(&gpu_qwen4_hot.step);

    // Warmed-up paired interleaved A/B GPU speed benchmark suite (includes fail-closed v1 vs v2 A/B gate).
    const gpu_bench_mod = b.createModule(.{
        .root_source_file = b.path("tests/gpu_speed_bench.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .link_libc = true,
        .imports = &gpu_imports,
    });
    const gpu_bench = b.addTest(.{
        .name = "turbonax-gpu-bench",
        .root_module = gpu_bench_mod,
        .filters = filters,
    });
    const run_gpu_bench = b.addRunArtifact(gpu_bench);
    run_gpu_bench.has_side_effects = true;
    const gpu_bench_step = b.step("gpu-bench", "Run warmed-up paired interleaved A/B GPU speed benchmarks + v1 vs v2 regression gate");
    gpu_bench_step.dependOn(&run_gpu_bench.step);
    gpu_bench_step.dependOn(&run_gpu_ab_gate.step);
}
