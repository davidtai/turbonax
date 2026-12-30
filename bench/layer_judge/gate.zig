// SPDX-License-Identifier: Apache-2.0
//! Entrypoints for `layer_judge` (`codesize`, `bits`, `control`, `paired`) across all 3 served modes:
//!   - `gdn`    (`M = 1` GDN + MoE layer)
//!   - `attn`   (`M = 1` Attention + MoE layer, 16K sparse QSA)
//!   - `verify` (`M in {2, 4, 8}` linear-verify GDN + MoE layer)

const pc = @import("pack_config.zig");
const layer = @import("layer.zig");
const attn_layer = @import("attn_layer.zig");
const full_layer = @import("full_layer.zig");
const verify_layer = @import("verify_layer.zig");
const prompt_layer = @import("prompt_layer.zig");

test "layer-judge-codesize: exact AGX Mach-O __TEXT,__text machine-code bytes before vs after" {
    const cfg = try pc.JudgeConfig.fromEnv();
    switch (cfg.mode) {
        .gdn => try layer.runCodeSize(),
        .attn => try attn_layer.runCodeSize(),
        .full => try full_layer.runCodeSize(),
        .verify => try verify_layer.runCodeSize(),
        .prompt => try prompt_layer.runCodeSize(),
    }
}

test "layer-judge-bits: 0-ULP bit-exact parity over chained cold layers (base, copy, cand)" {
    const cfg = try pc.JudgeConfig.fromEnv();
    switch (cfg.mode) {
        .gdn => try layer.runBits(),
        .attn => try attn_layer.runBits(),
        .full => try full_layer.runBits(),
        .verify => try verify_layer.runBits(),
        .prompt => try prompt_layer.runBits(),
    }
}

test "layer-judge-control: disjoint per-arm MSL+PSOs, served launch check, and rt_jit=0" {
    const cfg = try pc.JudgeConfig.fromEnv();
    switch (cfg.mode) {
        .gdn => try layer.runControl(),
        .attn => try attn_layer.runControl(),
        .full => try full_layer.runControl(),
        .verify => try verify_layer.runControl(),
        .prompt => try prompt_layer.runControl(),
    }
}

test "layer-judge-paired: cold-DRAM whole-layer PairedGate (control + layer + optional alone)" {
    const cfg = try pc.JudgeConfig.fromEnv();
    switch (cfg.mode) {
        .gdn => try layer.runPaired(),
        .attn => try attn_layer.runPaired(),
        .full => try full_layer.runPaired(),
        .verify => try verify_layer.runPaired(),
        .prompt => try prompt_layer.runPaired(),
    }
}
