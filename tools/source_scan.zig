// SPDX-License-Identifier: Apache-2.0
//! Text helpers shared by the source audits in `tests/`.

const std = @import("std");

pub fn isIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or
        (ch >= 'A' and ch <= 'Z') or
        (ch >= '0' and ch <= '9') or
        ch == '_';
}

/// Replaces comments (`// ...`) and string/char literals with spaces while preserving newlines
/// so brace matching and identifier scanning never trigger on comments or string contents.
/// Every byte keeps its offset.
pub fn stripCommentsAndStrings(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out = try allocator.alloc(u8, src.len);
    var i: usize = 0;
    while (i < src.len) {
        const ch = src[i];
        if (ch == '/' and i + 1 < src.len and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) out[i] = ' ';
            continue;
        }
        if (ch == '\\' and i + 1 < src.len and src[i + 1] == '\\') {
            while (i < src.len and src[i] != '\n') : (i += 1) out[i] = ' ';
            continue;
        }
        if (ch == '"' or ch == '\'') {
            const q = ch;
            out[i] = ' ';
            i += 1;
            while (i < src.len) {
                const c = src[i];
                out[i] = if (c == '\n') '\n' else ' ';
                i += 1;
                if (c == '\\' and i < src.len) {
                    out[i] = if (src[i] == '\n') '\n' else ' ';
                    i += 1;
                } else if (c == q) {
                    break;
                }
            }
            continue;
        }
        out[i] = ch;
        i += 1;
    }
    return out;
}

pub fn findMatchingBrace(code: []const u8, open_idx: usize) ?usize {
    var depth: usize = 0;
    var i: usize = open_idx;
    while (i < code.len) : (i += 1) {
        if (code[i] == '{') {
            depth += 1;
        } else if (code[i] == '}') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}
