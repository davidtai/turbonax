// SPDX-License-Identifier: Apache-2.0
//! The table that a launch for many requests reads: one `Request` per request. Shader twin:
//! `groups/common/kernels/request_table.qkh.hpp`.
//!
//! The states of the requests lie in pools with one slice per place. Two more buffers belong to a commit, because the
//! GPU may write them: `acc_lens [requests]` i32 (accepted rows; 0 or less commits nothing) and `path [all rows]` i32
//! (entry `row0 + j` names the row of accepted token `j`, counted from `row0`).

const std = @import("std");
const qs = @import("quicksilver");

/// Requests in one launch, and places in one pool.
pub const MAX_REQUESTS: u32 = 256;
/// Rows of one request in one step: the last token and up to 15 drafts.
pub const MAX_ROWS: u32 = 16;

pub const Request = extern struct {
    /// Slice of every pool that belongs to the request.
    place: u32,
    /// First row of the request in the packed step tensors.
    row0: u32,
    /// Rows of the request in this step.
    rows: u32,
    /// Tokens of the request before this step.
    pos: u32,
};

/// Columns of the table tensor `[>= requests, WORDS]` u32.
pub const WORDS: u32 = @sizeOf(Request) / @sizeOf(u32);

pub const Limits = struct {
    /// Rows of all requests in the packed step tensors.
    m_tot: u32,
    /// Places of the pools.
    places: u32,
    /// Tokens that one place can hold.
    cap: u32,
};

/// Refuses a request outside its limits, and two requests with one place or one step row: their writes would race.
/// The requests must come in the order of their rows; unused rows between them are fine.
pub fn check(requests: []const Request, limits: Limits) error{InvalidShape}!void {
    if (requests.len == 0 or requests.len > MAX_REQUESTS or limits.places > MAX_REQUESTS) return error.InvalidShape;
    var used: std.StaticBitSet(MAX_REQUESTS) = .empty;
    var rows_end: u32 = 0;
    for (requests) |r| {
        if (r.place >= limits.places or used.isSet(r.place)) return error.InvalidShape;
        used.set(r.place);
        if (r.rows == 0 or r.rows > MAX_ROWS) return error.InvalidShape;
        if (r.row0 < rows_end or r.row0 > limits.m_tot or r.rows > limits.m_tot - r.row0) return error.InvalidShape;
        rows_end = r.row0 + r.rows;
        if (r.pos > limits.cap or r.rows > limits.cap - r.pos) return error.InvalidShape;
    }
}

/// Copies checked `requests` into the host-visible `table`. It must stay untouched until the GPU has read it.
pub fn write(table: qs.Tensor, requests: []const Request) error{InvalidShape}!void {
    const words = table.hostSlice(u32) orelse return error.InvalidShape;
    const src: []const u32 = @ptrCast(requests);
    if (words.len < src.len) return error.InvalidShape;
    @memcpy(words[0..src.len], src);
}

test "request_table: a request must fit its limits and own its place" {
    const limits: Limits = .{ .m_tot = 9, .places = 4, .cap = 64 };
    // Places in any order with a gap. The second request ends exactly at every limit.
    const ok = [_]Request{
        .{ .place = 3, .row0 = 0, .rows = 1, .pos = 0 },
        .{ .place = 1, .row0 = 1, .rows = 8, .pos = 56 },
    };
    try check(&ok, limits);

    const max = std.math.maxInt(u32);
    const Bad = struct { field: std.meta.FieldEnum(Request), value: u32 };
    for ([_]Bad{
        .{ .field = .place, .value = 3 }, // the place of the first request
        .{ .field = .place, .value = 4 },
        .{ .field = .place, .value = max },
        .{ .field = .row0, .value = 0 }, // the row of the first request
        .{ .field = .row0, .value = 2 },
        .{ .field = .row0, .value = max },
        .{ .field = .rows, .value = 0 },
        .{ .field = .rows, .value = 9 },
        .{ .field = .pos, .value = 57 },
        .{ .field = .pos, .value = max },
    }) |bad| {
        var requests = ok;
        switch (bad.field) {
            inline else => |f| @field(requests[1], @tagName(f)) = bad.value,
        }
        try std.testing.expectError(error.InvalidShape, check(&requests, limits));
    }
    try std.testing.expectError(error.InvalidShape, check(&.{}, limits));

    const wide: Limits = .{ .m_tot = 4096, .places = MAX_REQUESTS, .cap = 4096 };
    try check(&.{.{ .place = 0, .row0 = 0, .rows = MAX_ROWS, .pos = 0 }}, wide);
    try std.testing.expectError(error.InvalidShape, check(&.{.{ .place = 0, .row0 = 0, .rows = MAX_ROWS + 1, .pos = 0 }}, wide));

    var many: [MAX_REQUESTS + 1]Request = undefined;
    for (&many, 0..) |*r, i| r.* = .{ .place = @intCast(i), .row0 = @intCast(i), .rows = 1, .pos = 0 };
    try check(many[0..MAX_REQUESTS], wide);
    var wider = wide;
    wider.places = MAX_REQUESTS + 1;
    try std.testing.expectError(error.InvalidShape, check(&many, wide));
    try std.testing.expectError(error.InvalidShape, check(many[0..1], wider));
}
