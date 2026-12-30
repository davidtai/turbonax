// SPDX-License-Identifier: Apache-2.0
//! Served M=1 HINT GDN+MoE pack configurations (`hint8`, `hint6`, `hint5`, `hint4`), role masks,
//! bundle lookups, and deterministic tensor fillers for `layer_judge`.

const std = @import("std");
const qs = @import("quicksilver");

pub const HC: u32 = 4;
pub const HIDDEN: u32 = 2048;
pub const KH: u32 = HC * HIDDEN; // 8192
pub const N_DOWN: u32 = 256;
pub const NB_2048: u32 = HIDDEN / 256; // 8
pub const NB_4096: u32 = 4096 / 256; // 16

pub const GDN_HV: u32 = 32;
pub const GDN_HK: u32 = 16;
pub const GDN_KD: u32 = 128;
pub const GDN_QKV: u32 = 8192;
pub const GDN_Z: u32 = 4096;
pub const HINT_GDN_N: u32 = 12288;

pub const ATTN_HQ: u32 = 16;
pub const ATTN_HKV: u32 = 2;
pub const ATTN_HD: u32 = 256;
pub const ATTN_N: u32 = 9856; // 8192 Q+gate + 512 K + 512 V + 640 idx_qk
pub const O_PROJ_K: u32 = ATTN_HQ * ATTN_HD; // 4096
pub const QSA_NH: u32 = 4;
pub const QSA_HD: u32 = 128;
pub const ROPE_DIM: u32 = 64;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const KV_POS: u32 = 18236;
pub const KV_LEN: u32 = KV_POS + 1;
pub const KV_MAX_SEQ: u32 = 18240;
pub const QSA_RATIO: u32 = 4;
pub const NB_HIST: u32 = KV_POS / QSA_RATIO; // 4559
pub const QSA_TOPK: u32 = 512;
pub const SDPA_SCALE: f32 = 1.0 / 16.0;

pub const E_DIM: u32 = 256;
pub const TOPK: u32 = 8;
pub const INTER: u32 = 512;
pub const NS: u32 = 512;
pub const ACT_ELEMS: u32 = TOPK * INTER + NS; // 4608

pub const N_LAYERS: usize = 8;
pub const N_ATTN_LAYERS: usize = 6;
pub const N_KV_BANKS: usize = 4;
pub const N_VERIFY_LAYERS: usize = 6;
pub const N_MOE_BANKS: usize = 2;
pub const MAX_FULL_LAYERS: usize = 40;
pub const SERVED_FULL_ATTN_INTERVAL: u32 = 4;
/// `4 * microbench.reps` (`4 * 12 = 48`): A-A noise rounds call arm A `48` times while arm B runs `0`,
/// so modulo `48` both arms return to exact slot lockstep for every timed A-B pair.
pub const N_CB_SLOTS: usize = 48;
pub const JUDGE_SRC_REV: []const u8 = std.mem.trim(u8, @embedFile("JUDGE_REV"), " \t\r\n");
pub const ALONE_REPS: usize = 4;
pub const EXTRA_COLD_SLOTS: usize = 128;
pub const SUPPORTED_EXTRA_ROWS = [_]u32{ 2, 4, 8, 16 };
pub const SUPPORTED_VERIFY_ROWS = [_]u32{ 2, 4, 8 };

pub const LayerMode = enum {
    gdn,
    attn,
    full,
    verify,
    prompt,

    pub fn name(self: LayerMode) []const u8 {
        return @tagName(self);
    }

    pub fn parse(s: []const u8) !LayerMode {
        if (std.mem.eql(u8, s, "gdn")) return .gdn;
        if (std.mem.eql(u8, s, "attn")) return .attn;
        if (std.mem.eql(u8, s, "full")) return .full;
        if (std.mem.eql(u8, s, "verify")) return .verify;
        if (std.mem.eql(u8, s, "prompt")) return .prompt;
        return error.InvalidJudgeMode;
    }
};

pub const ExtraRowSet = struct {
    bits: u8 = 0,

    pub fn has(self: ExtraRowSet, m: u32) bool {
        inline for (SUPPORTED_EXTRA_ROWS, 0..) |v, i| {
            if (m == v) return (self.bits & (@as(u8, 1) << @intCast(i))) != 0;
        }
        return false;
    }

    pub fn add(self: *ExtraRowSet, m: u32) !void {
        inline for (SUPPORTED_EXTRA_ROWS, 0..) |v, i| {
            if (m == v) {
                self.bits |= (@as(u8, 1) << @intCast(i));
                return;
            }
        }
        return error.UnsupportedExtraRowCount;
    }

    pub fn count(self: ExtraRowSet) usize {
        return @popCount(self.bits);
    }
};

pub const PackId = enum {
    hint8,
    hint8e5,
    hint8e6,
    hint6,
    hint5,
    hint4,

    pub fn name(self: PackId) []const u8 {
        return switch (self) {
            .hint8 => "hint8",
            .hint8e5 => "hint8e5",
            .hint8e6 => "hint8e6",
            .hint6 => "hint6",
            .hint5 => "hint5",
            .hint4 => "hint4",
        };
    }

    pub fn parse(s: []const u8) !PackId {
        if (std.mem.eql(u8, s, "hint8") or std.mem.eql(u8, s, "HINT8-E4-P4") or std.mem.eql(u8, s, "HINT8-E4")) return .hint8;
        if (std.mem.eql(u8, s, "hint8e5") or std.mem.eql(u8, s, "HINT8-E5-P4") or std.mem.eql(u8, s, "HINT8-E5")) return .hint8e5;
        if (std.mem.eql(u8, s, "hint8e6") or std.mem.eql(u8, s, "HINT8-E6-P4") or std.mem.eql(u8, s, "HINT8-E6")) return .hint8e6;
        if (std.mem.eql(u8, s, "hint6") or std.mem.eql(u8, s, "HINT6-E4-P4") or std.mem.eql(u8, s, "HINT6-E4")) return .hint6;
        if (std.mem.eql(u8, s, "hint5") or std.mem.eql(u8, s, "HINT5-E3-P4") or std.mem.eql(u8, s, "HINT5-E3")) return .hint5;
        if (std.mem.eql(u8, s, "hint4") or std.mem.eql(u8, s, "HINT4-E2-P4") or std.mem.eql(u8, s, "HINT4-E2")) return .hint4;
        return error.InvalidJudgePack;
    }

    pub fn isHint8Trunk(self: PackId) bool {
        return self == .hint8 or self == .hint8e5 or self == .hint8e6;
    }

    pub fn isPackedTrunk(self: PackId) bool {
        return !self.isHint8Trunk();
    }
};

pub const Role = enum(u5) {
    hc_l1,
    hc_l2,
    gdn_ab,
    gdn_in,
    gdn_step,
    gdn_ng,
    gdn_out,
    attn_rot,
    qkvi,
    qsa_prep,
    qsa_score,
    qsa_select,
    qsa_parts,
    qsa_merge,
    o_proj,
    router,
    moe_s1,
    moe_mid,
    moe_s2,

    pub const ALL = [_]Role{
        .hc_l1,
        .hc_l2,
        .gdn_ab,
        .gdn_in,
        .gdn_step,
        .gdn_out,
        .router,
        .moe_s1,
        .moe_mid,
        .moe_s2,
    };
    pub const ATTN_ALL = [_]Role{
        .hc_l1,
        .hc_l2,
        .attn_rot,
        .qkvi,
        .qsa_prep,
        .qsa_score,
        .qsa_select,
        .qsa_parts,
        .qsa_merge,
        .o_proj,
        .router,
        .moe_s1,
        .moe_mid,
        .moe_s2,
    };
    pub const FULL_ALL = [_]Role{
        .hc_l1,
        .hc_l2,
        .gdn_ab,
        .gdn_in,
        .gdn_step,
        .gdn_out,
        .attn_rot,
        .qkvi,
        .qsa_prep,
        .qsa_score,
        .qsa_select,
        .qsa_parts,
        .qsa_merge,
        .o_proj,
        .router,
        .moe_s1,
        .moe_mid,
        .moe_s2,
    };
    pub const VERIFY_ALL = [_]Role{
        .hc_l1,
        .hc_l2,
        .attn_rot,
        .gdn_in,
        .gdn_step,
        .gdn_ng,
        .gdn_out,
        .router,
        .moe_s1,
        .moe_mid,
        .moe_s2,
    };
    pub const EVERY = [_]Role{
        .hc_l1,
        .hc_l2,
        .gdn_ab,
        .gdn_in,
        .gdn_step,
        .gdn_ng,
        .gdn_out,
        .attn_rot,
        .qkvi,
        .qsa_prep,
        .qsa_score,
        .qsa_select,
        .qsa_parts,
        .qsa_merge,
        .o_proj,
        .router,
        .moe_s1,
        .moe_mid,
        .moe_s2,
    };
    pub const COUNT: usize = ALL.len;

    pub fn name(self: Role) []const u8 {
        return @tagName(self);
    }
};

pub const RoleSet = struct {
    bits: u32 = 0,

    pub fn has(self: RoleSet, r: Role) bool {
        return (self.bits & (@as(u32, 1) << @backingInt(r))) != 0;
    }

    pub fn add(self: *RoleSet, r: Role) void {
        self.bits |= (@as(u32, 1) << @backingInt(r));
    }

    pub fn count(self: RoleSet) usize {
        return @popCount(self.bits);
    }

    pub fn formatList(self: RoleSet, buf: []u8) []const u8 {
        var pos: usize = 0;
        for (Role.EVERY) |r| {
            if (self.has(r)) {
                if (pos > 0 and pos < buf.len) {
                    buf[pos] = ',';
                    pos += 1;
                }
                const nm = r.name();
                const n = @min(nm.len, buf.len - pos);
                @memcpy(buf[pos .. pos + n], nm[0..n]);
                pos += n;
            }
        }
        return buf[0..pos];
    }
};

pub const JudgeConfig = struct {
    mode: LayerMode = .gdn,
    verify_m: u32 = 1,
    pack: PackId,
    use_gdn_1disp: bool,
    use_mid_in_s2: bool,
    run_solo: bool,
    per_role: bool = false,
    allow_identical: bool,
    roles_override: ?RoleSet,
    extra_rows: ExtraRowSet = .{},

    pub fn fromEnv() !JudgeConfig {
        const mode = if (std.c.getenv("JUDGE_MODE")) |m| try LayerMode.parse(std.mem.span(m)) else .gdn;
        const verify_m: u32 = if (std.c.getenv("JUDGE_M")) |ms|
            try std.fmt.parseInt(u32, std.mem.span(ms), 10)
        else if (mode == .verify)
            4
        else if (mode == .prompt)
            512
        else
            1;
        if (mode == .verify) {
            if (verify_m != 2 and verify_m != 4 and verify_m != 8) return error.UnsupportedVerifyRowCount;
        } else if (mode == .prompt) {
            if (verify_m != 512 and verify_m != 4096) return error.UnsupportedPromptRowCount;
        } else if (verify_m != 1) {
            return error.InvalidRowCountForM1Mode;
        }

        const pack = if (std.c.getenv("JUDGE_PACK")) |p| try PackId.parse(std.mem.span(p)) else .hint8;
        const gdn_2disp = envFlag("JUDGE_GDN_2DISP");
        const mid_unfused = envFlag("JUDGE_MID_UNFUSED");
        const solo = !envFlagEq("JUDGE_SOLO", "0");
        const per_role = envFlag("JUDGE_PER_ROLE");
        const allow_ident = envFlag("JUDGE_ALLOW_IDENTICAL");

        const use_gdn_1disp = (mode == .gdn or mode == .full) and !gdn_2disp;
        const use_mid_in_s2 = (mode == .gdn or mode == .attn or mode == .full) and (pack == .hint8) and !mid_unfused;

        var extra_rows: ExtraRowSet = .{};
        if (std.c.getenv("JUDGE_EXTRA_ROWS")) |raw_rows| {
            const rval = std.mem.span(raw_rows);
            if (rval.len > 0 and !std.mem.eql(u8, rval, "none")) {
                var rit = std.mem.tokenizeAny(u8, rval, ", ");
                while (rit.next()) |tok| {
                    const m = try std.fmt.parseInt(u32, tok, 10);
                    try extra_rows.add(m);
                }
            }
        }

        const active_roles: []const Role = switch (mode) {
            .gdn => &Role.ALL,
            .attn => &Role.ATTN_ALL,
            .full => &Role.FULL_ALL,
            .verify => &Role.VERIFY_ALL,
            .prompt => &.{},
        };

        var roles_override: ?RoleSet = null;
        if (std.c.getenv("JUDGE_ROLES")) |raw| {
            const val = std.mem.span(raw);
            if (val.len > 0 and !std.mem.eql(u8, val, "auto")) {
                var set: RoleSet = .{};
                var it = std.mem.tokenizeAny(u8, val, ", ");
                while (it.next()) |tok| {
                    if (std.mem.eql(u8, tok, "all")) {
                        for (active_roles) |r| {
                            if (r == .moe_mid and use_mid_in_s2) continue;
                            set.add(r);
                        }
                    } else if (std.mem.eql(u8, tok, "hc")) {
                        set.add(.hc_l1);
                        set.add(.hc_l2);
                    } else if (std.mem.eql(u8, tok, "moe")) {
                        set.add(.moe_s1);
                        if (!use_mid_in_s2) set.add(.moe_mid);
                        set.add(.moe_s2);
                    } else if (std.mem.eql(u8, tok, "qsa")) {
                        set.add(.qsa_prep);
                        set.add(.qsa_score);
                        set.add(.qsa_select);
                        set.add(.qsa_parts);
                        set.add(.qsa_merge);
                    } else if (std.meta.stringToEnum(Role, tok)) |r| {
                        set.add(r);
                    } else {
                        return error.InvalidJudgeRole;
                    }
                }
                if (use_mid_in_s2 and set.has(.moe_mid)) return error.MidRoleInactiveWithFusedS2;
                if (set.count() == 0) return error.EmptyJudgeRoles;
                roles_override = set;
            }
        }

        return .{
            .mode = mode,
            .verify_m = verify_m,
            .pack = pack,
            .use_gdn_1disp = use_gdn_1disp,
            .use_mid_in_s2 = use_mid_in_s2,
            .run_solo = solo,
            .per_role = per_role,
            .allow_identical = allow_ident,
            .roles_override = roles_override,
            .extra_rows = extra_rows,
        };
    }

    pub fn roleActive(self: JudgeConfig, r: Role) bool {
        if (r == .moe_mid and self.use_mid_in_s2) return false;
        const list: []const Role = switch (self.mode) {
            .gdn => &Role.ALL,
            .attn => &Role.ATTN_ALL,
            .full => &Role.FULL_ALL,
            .verify => &Role.VERIFY_ALL,
            .prompt => &.{},
        };
        for (list) |x| {
            if (x == r) return true;
        }
        return false;
    }
};

pub fn envFlag(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn envFlagEq(name: [*:0]const u8, expected: []const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    return std.mem.eql(u8, std.mem.span(raw), expected);
}

pub fn findBundleByFnOpt(bundles: []const qs.KernelBundle, fn_name: []const u8) ?qs.KernelBundle {
    for (bundles) |b| {
        if (std.mem.eql(u8, b.fn_name_z, fn_name)) return b;
    }
    return null;
}

pub fn findBundleByFn(bundles: []const qs.KernelBundle, fn_name: []const u8) qs.KernelBundle {
    return findBundleByFnOpt(bundles, fn_name) orelse @panic("missing expected served KernelBundle");
}

pub fn fcEqual(a: qs.FnConstants, b: qs.FnConstants) bool {
    const sa = a.slice();
    const sb = b.slice();
    if (sa.len != sb.len) return false;
    for (sa, sb) |x, y| {
        if (x.index != y.index or x.kind != y.kind or x.value != y.value) return false;
    }
    return true;
}

pub const CapturedDispatch = struct {
    bundle: qs.KernelBundle,
    fc: qs.FnConstants,
    grid: [3]u32,
    tg: [3]u32,

    pub fn equal(a: CapturedDispatch, b: CapturedDispatch) bool {
        return bundlesEqual(a.bundle, b.bundle) and
            fcEqual(a.fc, b.fc) and
            std.mem.eql(u32, &a.grid, &b.grid) and
            std.mem.eql(u32, &a.tg, &b.tg);
    }
};

/// Runs a single real public encoder call on a `stubVTable(.metal)` device with
/// `qs.ReplayGraph` attached to capture its exact `(bundle, fc, grid, tg)`.
pub const StubCapture = struct {
    const Entry = struct {
        bundle: qs.KernelBundle,
        fc: qs.FnConstants,
    };
    var entries: [32]Entry = undefined;
    var count: usize = 0;
    var next_ptr: usize = 0x100000;

    fn push(src: []const u8, name: [:0]const u8, mode: qs.MathMode, fc: qs.FnConstants) qs.backend.CompiledKernel {
        if (count < entries.len) {
            entries[count] = .{
                .bundle = .{ .fn_name_z = name, .msl_source = src, .math_mode = mode },
                .fc = fc,
            };
            count += 1;
        }
        const raw = next_ptr;
        next_ptr += 0x100;
        return .{
            .raw = @ptrFromInt(raw),
            .max_threads_per_block = 1024,
            .warp_size = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = null,
        };
    }

    fn compile(_: *anyopaque, _: qs.KernelLanguage, src: []const u8, name: [:0]const u8, mode: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
        return push(src, name, mode, .none);
    }

    fn compileFc(_: *anyopaque, _: qs.KernelLanguage, src: []const u8, name: [:0]const u8, mode: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
        return push(src, name, mode, fc.*);
    }

    fn noopKernel(_: *anyopaque, _: *anyopaque) void {}
    fn noopBarrier(_: *anyopaque) void {}
    fn noopLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}

    pub fn run(allocator: std.mem.Allocator, ctx: anytype, comptime func: anytype) !CapturedDispatch {
        return runAt(allocator, ctx, func, false);
    }

    pub fn runFirst(allocator: std.mem.Allocator, ctx: anytype, comptime func: anytype) !CapturedDispatch {
        return runAt(allocator, ctx, func, true);
    }

    fn runAt(allocator: std.mem.Allocator, ctx: anytype, comptime func: anytype, first: bool) !CapturedDispatch {
        count = 0;
        next_ptr = 0x100000;
        var vt = qs.backend.stubVTable(.metal);
        vt.kernelCompile = compile;
        vt.kernelCompileFc = compileFc;
        qs.backend.setTestEncoderHooksForTest(&vt, .{
            .encSetKernel = noopKernel,
            .encBarrier = noopBarrier,
            .encLaunchBlocks = noopLaunch,
        });
        const fake_dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x200000),
            .info = .{},
            .env = try qs.config.snapshot(),
            .facts = null,
        };
        var fake_pc = qs.PipelineCache.init(allocator);
        defer fake_pc.deinit();
        var rg = qs.ReplayGraph.init(allocator);
        defer rg.deinit();
        var enc: qs.Encoder = .{ .vt = &vt, .raw = null };
        try enc.attachRecorder(&rg);
        try func(ctx, fake_dev, &fake_pc, &enc);
        try enc.attachRecorder(null);
        if (rg.cmdCount() == 0) return error.NoDispatchCaptured;
        const cmd = rg.cmdSummary(if (first) 0 else rg.cmdCount() - 1).?;
        var matched: ?Entry = null;
        var ci: usize = count;
        while (ci > 0) {
            ci -= 1;
            if (qs.op_contract.kernelId(entries[ci].bundle.fn_name_z) == cmd.kernel_id) {
                matched = entries[ci];
                break;
            }
        }
        const m = matched orelse return error.BundleNotCaptured;
        return .{
            .bundle = m.bundle,
            .fc = m.fc,
            .grid = cmd.grid,
            .tg = cmd.tg,
        };
    }

    pub fn runFirstKernelId(allocator: std.mem.Allocator, ctx: anytype, comptime func: anytype) !u64 {
        count = 0;
        next_ptr = 0x100000;
        var vt = qs.backend.stubVTable(.metal);
        vt.kernelCompile = compile;
        vt.kernelCompileFc = compileFc;
        qs.backend.setTestEncoderHooksForTest(&vt, .{
            .encSetKernel = noopKernel,
            .encBarrier = noopBarrier,
            .encLaunchBlocks = noopLaunch,
        });
        const fake_dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x200000),
            .info = .{},
            .env = try qs.config.snapshot(),
            .facts = null,
        };
        var fake_pc = qs.PipelineCache.init(allocator);
        defer fake_pc.deinit();
        var rg = qs.ReplayGraph.init(allocator);
        defer rg.deinit();
        var enc: qs.Encoder = .{ .vt = &vt, .raw = null };
        try enc.attachRecorder(&rg);
        try func(ctx, fake_dev, &fake_pc, &enc);
        try enc.attachRecorder(null);
        if (rg.cmdCount() == 0) return error.NoDispatchCaptured;
        return rg.cmdSummary(0).?.kernel_id;
    }
};

pub fn bundlesEqual(a: qs.KernelBundle, b: qs.KernelBundle) bool {
    if (!std.mem.eql(u8, a.fn_name_z, b.fn_name_z)) return false;
    if (a.math_mode != b.math_mode) return false;
    const sa = a.msl_source orelse return false;
    const sb = b.msl_source orelse return false;
    return std.mem.eql(u8, sa, sb);
}

pub fn compileBundleStaticFc(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    bundle: qs.KernelBundle,
    fc: ?*const qs.FnConstants,
) !qs.Pipeline {
    const target = bundle.sourceFor(.metal) orelse return error.UnsupportedOperation;
    if (fc) |f| {
        return cache.getOrCompileStaticFc(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, f);
    }
    return cache.getOrCompileStatic(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode);
}

pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
}

pub fn fillU8Fast(dst: []u8, seed: u64) void {
    var st = seed;
    const dst64 = std.mem.bytesAsSlice(u64, dst[0 .. dst.len & ~@as(usize, 7)]);
    for (dst64) |*w| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        w.* = st;
    }
    var i = dst64.len * 8;
    while (i < dst.len) : (i += 1) {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        dst[i] = @truncate(st >> 24);
    }
}

pub fn fillI8Fast(dst: []i8, seed: u64) void {
    fillU8Fast(std.mem.sliceAsBytes(dst), seed);
}

pub fn fillF32Range(dst: []f32, seed: u64, lo: f32, hi: f32) void {
    var st = seed;
    const span = hi - lo;
    for (dst) |*v| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        const frac: f32 = @as(f32, @floatFromInt((st >> 40) & 0xFFFF)) / 65536.0;
        v.* = lo + span * frac;
    }
}

pub fn fillBf16Range(dst: []u16, seed: u64, scale: f32) void {
    var st = seed;
    for (dst) |*v| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        const frac: f32 = @as(f32, @floatFromInt((st >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = f32ToBf16(frac * scale);
    }
}

pub fn fillBf16Pos(dst: []u16, seed: u64, lo: f32, hi: f32) void {
    var st = seed;
    const span = hi - lo;
    for (dst) |*v| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        const frac: f32 = @as(f32, @floatFromInt((st >> 40) & 0xFFFF)) / 65536.0;
        v.* = f32ToBf16(lo + span * frac);
    }
}

pub fn bytes(t: qs.Tensor) []u8 {
    return @as([*]u8, @ptrCast(t.hostPtr().?))[0..t.nbytes()];
}

pub fn expectFiniteNonZeroBf16(raw: []const u8) !void {
    const words = std.mem.bytesAsSlice(u16, raw);
    var nonzero: usize = 0;
    for (words) |w| {
        if ((w & 0x7F80) == 0x7F80) return error.NonFiniteOutput;
        if ((w & 0x7FFF) != 0) nonzero += 1;
    }
    if (nonzero == 0) return error.AllZeroOutput;
}

fn splitmix64(x: u64) u64 {
    var z = x +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Populates a `[1, 256]` BF16 router-logits vector with 8 strictly distinct, well-separated
/// top-8 experts (zero BF16 tie ambiguity) and writes matching `inds` and normalized `scores`.
pub fn fillDistinctTop8Logits(
    logits_bf16: []u16,
    inds_out: []u32,
    scores_bf16: []u16,
    seed: u64,
) void {
    var st = splitmix64(seed);
    for (logits_bf16) |*dst| {
        st = splitmix64(st);
        const frac: f32 = @as(f32, @floatFromInt((st >> 40) & 0xFFFF)) / 65536.0;
        dst.* = f32ToBf16(-4.0 + 3.0 * frac);
    }
    var picked: [TOPK]u32 = undefined;
    var sum_exp: f32 = 0.0;
    var exps: [TOPK]f32 = undefined;
    for (0..TOPK) |k| {
        var ex: u32 = 0;
        while (true) {
            st = splitmix64(st);
            ex = @intCast((st >> 32) % E_DIM);
            var dup = false;
            for (0..k) |j| if (picked[j] == ex) {
                dup = true;
                break;
            };
            if (!dup) break;
        }
        picked[k] = ex;
        const val: f32 = 6.5 - 0.35 * @as(f32, @floatFromInt(k));
        logits_bf16[ex] = f32ToBf16(val);
        inds_out[k] = ex;
        exps[k] = @exp(val - 6.5);
        sum_exp += exps[k];
    }
    for (0..TOPK) |k| {
        scores_bf16[k] = f32ToBf16(exps[k] / sum_exp);
    }
}

pub const PlanSource = enum {
    default_served_40,
    config_json,
};

/// Served multi-layer execution plan (`qwen4/src/config.zig`: `num_hidden_layers = 40`,
/// `full_attention_interval = 4`, `isFullAttn(li) = ((li + 1) % 4) == 0`), optionally loaded
/// from a model's `config.json` via `JUDGE_CONFIG_JSON`, and bounded by available host RAM.
pub const ServedLayerPlan = struct {
    n_layers: usize,
    n_gdn: usize,
    n_attn: usize,
    is_full_attn: [MAX_FULL_LAYERS]bool,
    host_ram_bytes: u64,
    gdn_arena_bytes: usize,
    attn_arena_bytes: usize,
    source: PlanSource,

    pub fn hostPhysicalRamBytes() u64 {
        var mem: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &mem, &len, null, 0) == 0 and mem >= 4 * 1024 * 1024 * 1024) {
            return mem;
        }
        return 32 * 1024 * 1024 * 1024;
    }

    /// Exact per-layer arena capacity (with alignment headroom) for one dedicated MoE bank + dense weights + state/KV.
    pub fn layerArenaBytes(pack: PackId, is_attn: bool) usize {
        const moe_mib: usize = switch (pack) {
            .hint8, .hint6 => 464,
            .hint8e5 => 560,
            .hint8e6 => 664,
            .hint5 => 368,
            .hint4 => 272,
        };
        const dense_mib: usize = if (is_attn) 96 else 64;
        return (moe_mib + dense_mib) * 1024 * 1024;
    }

    pub fn totalArenaBytes(self: ServedLayerPlan) u64 {
        return @as(u64, self.n_gdn) * @as(u64, self.gdn_arena_bytes) +
            @as(u64, self.n_attn) * @as(u64, self.attn_arena_bytes);
    }

    pub fn load(allocator: std.mem.Allocator, io: std.Io, pack: PackId) !ServedLayerPlan {
        var raw_n: usize = MAX_FULL_LAYERS;
        var full_mask: [MAX_FULL_LAYERS]bool = @splat(false);
        var src: PlanSource = .default_served_40;

        if (std.c.getenv("JUDGE_CONFIG_JSON")) |path_z| {
            const path = std.mem.span(path_z);
            if (path.len > 0) {
                src = .config_json;
                const data = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(2 * 1024 * 1024));
                defer allocator.free(data);
                const parsed = try std.json.parseFromSlice(std.json.Value, allocator, data, .{});
                defer parsed.deinit();
                const root = switch (parsed.value) {
                    .object => |o| o,
                    else => return error.InvalidServedConfigJson,
                };
                const cfg_obj = if (root.get("text_config")) |tc| switch (tc) {
                    .object => |o| o,
                    else => root,
                } else root;
                const nhl_val = cfg_obj.get("num_hidden_layers") orelse return error.MissingNumHiddenLayers;
                const nhl_i = switch (nhl_val) {
                    .integer => |v| v,
                    else => return error.InvalidNumHiddenLayers,
                };
                if (nhl_i <= 0 or nhl_i > MAX_FULL_LAYERS) return error.UnsupportedNumHiddenLayers;
                raw_n = @intCast(nhl_i);
                const interval: usize = if (cfg_obj.get("full_attention_interval")) |iv| switch (iv) {
                    .integer => |v| if (v > 0) @intCast(v) else return error.InvalidFullAttnInterval,
                    else => return error.InvalidFullAttnInterval,
                } else SERVED_FULL_ATTN_INTERVAL;
                if (cfg_obj.get("layer_types")) |lt_val| {
                    const arr = switch (lt_val) {
                        .array => |a| a.items,
                        else => return error.InvalidLayerTypes,
                    };
                    if (arr.len < raw_n) return error.LayerTypesTooShort;
                    for (0..raw_n) |li| {
                        const s = switch (arr[li]) {
                            .string => |st| st,
                            else => return error.InvalidLayerTypeEntry,
                        };
                        if (std.mem.eql(u8, s, "full_attention")) {
                            full_mask[li] = true;
                        } else if (std.mem.eql(u8, s, "linear_attention")) {
                            full_mask[li] = false;
                        } else {
                            return error.UnknownLayerType;
                        }
                    }
                } else {
                    for (0..raw_n) |li| {
                        full_mask[li] = ((li + 1) % interval) == 0;
                    }
                }
            }
        }
        if (src == .default_served_40) {
            for (0..raw_n) |li| {
                full_mask[li] = ((li + 1) % SERVED_FULL_ATTN_INTERVAL) == 0;
            }
        }

        if (std.c.getenv("JUDGE_MAX_LAYERS")) |ml_z| {
            const ml_s = std.mem.span(ml_z);
            if (ml_s.len > 0) {
                const ml = try std.fmt.parseInt(usize, ml_s, 10);
                if (ml < SERVED_FULL_ATTN_INTERVAL or ml > MAX_FULL_LAYERS) return error.InvalidMaxLayers;
                const rounded_ml = (ml / SERVED_FULL_ATTN_INTERVAL) * SERVED_FULL_ATTN_INTERVAL;
                if (rounded_ml < raw_n) raw_n = rounded_ml;
            }
        }

        const ram = hostPhysicalRamBytes();
        const budget: u64 = ram / 2;
        const gdn_bytes = layerArenaBytes(pack, false);
        const attn_bytes = layerArenaBytes(pack, true);

        var fit_n: usize = 0;
        var used: u64 = 128 * 1024 * 1024;
        for (0..raw_n) |li| {
            const need: u64 = if (full_mask[li]) attn_bytes else gdn_bytes;
            if (used + need > budget) break;
            used += need;
            fit_n = li + 1;
        }
        if (fit_n < 4) return error.InsufficientHostRamForServedPlan;
        // Keep a whole number of 4-layer served cycles whenever trimmed by RAM.
        if (fit_n < raw_n and fit_n >= SERVED_FULL_ATTN_INTERVAL) {
            fit_n = (fit_n / SERVED_FULL_ATTN_INTERVAL) * SERVED_FULL_ATTN_INTERVAL;
        }

        var n_gdn: usize = 0;
        var n_attn: usize = 0;
        for (0..fit_n) |li| {
            if (full_mask[li]) n_attn += 1 else n_gdn += 1;
        }
        if (n_gdn == 0 or n_attn == 0) return error.ServedPlanRequiresBothGdnAndAttn;

        return .{
            .n_layers = fit_n,
            .n_gdn = n_gdn,
            .n_attn = n_attn,
            .is_full_attn = full_mask,
            .host_ram_bytes = ram,
            .gdn_arena_bytes = gdn_bytes,
            .attn_arena_bytes = attn_bytes,
            .source = src,
        };
    }
};
