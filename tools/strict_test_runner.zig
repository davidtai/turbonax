// SPDX-License-Identifier: Apache-2.0
//! Fail-closed Zig 0.17.1 test runner for TurboNAX host tests and GPU gates.
//!
//! Enforces three invariants that Zig's default `test_runner.zig` does not:
//!   1. A run without a test fails, so a drifted hardcoded `.filters` entry is no pass.
//!   2. Runtime refusal of `error.SkipZigTest` (reported as `.fail` in both server
//!      and terminal modes) so GPU gates and strict unit tests never report green
//!      when a device check or precondition skips.
//!   3. `--filter=<text>` runs only named tests with the text in their name. The compiler's own filter also keeps
//!      every nameless `test {}` block, which would look like a match.
//!
//! `--filter-report=<file>` takes the number of tests that passed. With it a program without a match says so and does
//! not fail: `requireFilterMatch` in build.zig fails the step when no program had one.

const builtin = @import("builtin");
const std = @import("std");
const Io = std.Io;
const testing = std.testing;
const panic = std.debug.panic;

pub const std_options: std.Options = .{
    .logFn = log,
};

/// The tests of this run; `main` sets it.
var tests: []const std.builtin.TestFn = &.{};
var report_path: ?[]const u8 = null;
var log_err_count: usize = 0;
var fba_buffer: [8192]u8 = undefined;
var fba: std.heap.FixedBufferAllocator = .init(&fba_buffer);
var stdin_buffer: [4096]u8 = undefined;
var stdout_buffer: [4096]u8 = undefined;
var stdin_reader: Io.File.Reader = undefined;
var stdout_writer: Io.File.Writer = undefined;
const runner_threaded_io: Io = Io.Threaded.global_single_threaded.io();

pub fn main(init: std.process.Init.Minimal) void {
    @disableInstrumentation();

    const args = init.args.toSlice(fba.allocator()) catch |err|
        panic("unable to parse command line args: {t}", .{err});

    var listen = false;
    var filter: ?[]const u8 = null;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--listen=-")) {
            listen = true;
        } else if (std.mem.startsWith(u8, arg, "--seed=")) {
            testing.random_seed = std.fmt.parseUnsigned(u32, arg["--seed=".len..], 0) catch
                @panic("unable to parse --seed command line argument");
        } else if (std.mem.startsWith(u8, arg, "--cache-dir=")) {
            // Accepted for compatibility with `zig build`; unused without fuzzing.
        } else if (std.mem.startsWith(u8, arg, "--filter=")) {
            filter = arg["--filter=".len..];
        } else if (std.mem.startsWith(u8, arg, "--filter-report=")) {
            report_path = arg["--filter-report=".len..];
        } else {
            panic("unrecognized command line argument: {s}", .{arg});
        }
    }

    tests = if (filter) |text| namedTestsWith(text) catch @panic("OOM") else builtin.test_functions;
    if (tests.len == 0) {
        std.debug.print("strict_test_runner: no test to run{s}{s}\n", .{ if (filter != null) " with this text in its name: " else "", filter orelse "" });
        if (report_path == null) std.process.exit(1);
    }

    if (listen) {
        mainServer(init) catch |err| panic("internal test runner failure: {t}", .{err});
    } else {
        mainTerminal(init);
    }
}

/// Zig names a test `<file>.test.<name>`, a doc test `<file>.decltest.<name>` and a nameless block `<file>.test_<number>`.
fn namedTestsWith(text: []const u8) ![]const std.builtin.TestFn {
    var found: std.ArrayList(std.builtin.TestFn) = .empty;
    for (builtin.test_functions) |t| {
        const named = std.mem.indexOf(u8, t.name, ".test.") != null or std.mem.indexOf(u8, t.name, ".decltest.") != null;
        if (named and std.mem.indexOf(u8, t.name, text) != null) try found.append(std.heap.page_allocator, t);
    }
    return found.items;
}

fn writeReport(passed: usize) void {
    const path = report_path orelse return;
    var buf: [24]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, "{d}\n", .{passed}) catch unreachable;
    Io.Dir.cwd().writeFile(runner_threaded_io, .{ .sub_path = path, .data = line }) catch |err|
        panic("cannot write {s}: {t}", .{ path, err });
}

fn mainServer(init: std.process.Init.Minimal) !void {
    @disableInstrumentation();
    stdin_reader = .initStreaming(.stdin(), runner_threaded_io, &stdin_buffer);
    stdout_writer = .initStreaming(.stdout(), runner_threaded_io, &stdout_buffer);
    var server: std.zig.Server = .{
        .in = &stdin_reader.interface,
        .out = &stdout_writer.interface,
    };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);

    var passed: usize = 0;
    while (true) {
        const hdr = try server.receiveMessage();
        switch (hdr.tag) {
            .exit => {
                writeReport(passed);
                return std.process.exit(0);
            },
            .query_test_metadata => {
                var sa: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
                defer if (sa.deinit() != 0) @panic("internal test runner memory leak");
                const gpa = sa.allocator();

                var string_bytes: std.ArrayList(u8) = .empty;
                defer string_bytes.deinit(gpa);
                try string_bytes.append(gpa, 0);

                const test_fns = tests;
                const names = try gpa.alloc(u32, test_fns.len);
                defer gpa.free(names);
                const expected_panic_msgs = try gpa.alloc(u32, test_fns.len);
                defer gpa.free(expected_panic_msgs);

                for (test_fns, names, expected_panic_msgs) |test_fn, *name, *expected_panic_msg| {
                    name.* = @intCast(string_bytes.items.len);
                    try string_bytes.ensureUnusedCapacity(gpa, test_fn.name.len + 1);
                    string_bytes.appendSliceAssumeCapacity(test_fn.name);
                    string_bytes.appendAssumeCapacity(0);
                    expected_panic_msg.* = 0;
                }

                try server.serveTestMetadata(.{
                    .names = names,
                    .expected_panic_msgs = expected_panic_msgs,
                    .string_bytes = string_bytes.items,
                });
            },
            .run_test => {
                testing.environ = init.environ;
                testing.allocator_instance = .init(std.heap.page_allocator, .{
                    .canary = 0xc3a701ba,
                    .check_write_after_free = true,
                });
                testing.io_instance = .init(testing.allocator, .{
                    .argv0 = .init(init.args),
                    .environ = init.environ,
                });
                log_err_count = 0;
                const index = try server.receiveBody_u32();
                const test_fn = tests[index];

                try server.serveStringMessage(.test_started, &.{});

                const TestResults = std.zig.Server.Message.TestResults;
                const status: TestResults.Status = if (test_fn.func()) |_|
                    .pass
                else |err| switch (err) {
                    error.SkipZigTest => s: {
                        std.debug.print(
                            "strict_test_runner: refusing error.SkipZigTest in '{s}'\n",
                            .{test_fn.name},
                        );
                        break :s .fail;
                    },
                    else => s: {
                        std.debug.print("error: '{s}' failed: {t}\n", .{ test_fn.name, err });
                        if (@errorReturnTrace()) |trace| {
                            std.debug.dumpErrorReturnTrace(trace);
                        }
                        break :s .fail;
                    },
                };
                if (status == .pass) passed += 1;
                testing.io_instance.deinit();
                const leak_count = testing.allocator_instance.deinit();
                try server.serveTestResults(.{
                    .index = index,
                    .flags = .{
                        .status = status,
                        .fuzz = false,
                        .log_err_count = std.math.lossyCast(
                            @FieldType(TestResults.Flags, "log_err_count"),
                            log_err_count,
                        ),
                        .leak_count = std.math.lossyCast(
                            @FieldType(TestResults.Flags, "leak_count"),
                            leak_count,
                        ),
                    },
                });
            },
            else => {
                std.debug.print("unsupported message: {x}\n", .{@backingInt(hdr.tag)});
                std.process.exit(1);
            },
        }
    }
}

fn mainTerminal(init: std.process.Init.Minimal) void {
    @disableInstrumentation();

    const test_fn_list = tests;
    var ok_count: usize = 0;
    var fail_count: usize = 0;
    const root_node = std.Progress.start(runner_threaded_io, .{
        .root_name = "Test",
        .estimated_total_items = test_fn_list.len,
    });
    const have_tty = Io.File.stderr().isTty(runner_threaded_io) catch false;

    var leaks: usize = 0;
    for (test_fn_list, 0..) |test_fn, i| {
        testing.allocator_instance = .init(std.heap.page_allocator, .{
            .canary = 0xc3a701ba,
            .check_write_after_free = true,
        });
        testing.io_instance = .init(testing.allocator, .{
            .argv0 = .init(init.args),
            .environ = init.environ,
        });
        defer {
            testing.io_instance.deinit();
            if (testing.allocator_instance.deinit() != 0) leaks += 1;
        }
        testing.log_level = .warn;
        testing.environ = init.environ;

        const test_node = root_node.start(test_fn.name, 0);
        if (!have_tty) {
            std.debug.print("{d}/{d} {s}...", .{ i + 1, test_fn_list.len, test_fn.name });
        }
        if (test_fn.func()) |_| {
            ok_count += 1;
            test_node.end();
            if (!have_tty) std.debug.print("OK\n", .{});
        } else |err| {
            fail_count += 1;
            if (err == error.SkipZigTest) {
                if (have_tty) {
                    std.debug.print("{d}/{d} {s}...FAIL (SkipZigTest refused)\n", .{
                        i + 1, test_fn_list.len, test_fn.name,
                    });
                } else {
                    std.debug.print("FAIL (SkipZigTest refused)\n", .{});
                }
            } else {
                if (have_tty) {
                    std.debug.print("{d}/{d} {s}...FAIL ({t})\n", .{
                        i + 1, test_fn_list.len, test_fn.name, err,
                    });
                } else {
                    std.debug.print("FAIL ({t})\n", .{err});
                }
                if (@errorReturnTrace()) |trace| {
                    std.debug.dumpErrorReturnTrace(trace);
                }
            }
            test_node.end();
        }
    }
    root_node.end();
    writeReport(ok_count);
    if (ok_count == test_fn_list.len) {
        std.debug.print("All {d} tests passed.\n", .{ok_count});
    } else {
        std.debug.print("{d} passed; 0 skipped; {d} failed.\n", .{ ok_count, fail_count });
    }
    if (log_err_count != 0) {
        std.debug.print("{d} errors were logged.\n", .{log_err_count});
    }
    if (leaks != 0) {
        std.debug.print("{d} tests leaked memory.\n", .{leaks});
    }
    if (leaks != 0 or log_err_count != 0 or fail_count != 0) {
        std.process.exit(1);
    }
}

pub fn log(
    comptime message_level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    @disableInstrumentation();
    if (@backingInt(message_level) <= @backingInt(std.log.Level.err)) {
        log_err_count +|= 1;
    }
    if (@backingInt(message_level) <= @backingInt(testing.log_level)) {
        std.debug.print(
            "[" ++ @tagName(scope) ++ "] (" ++ @tagName(message_level) ++ "): " ++ format ++ "\n",
            args,
        );
    }
}
