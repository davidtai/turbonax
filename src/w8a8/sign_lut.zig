//! Comptime SplitMix64 sign-bit LUT (`k = 0..16383`) for zero-64-bit-ALU FWHT256 Metal kernels.

const std = @import("std");

/// Exact bit-for-bit SplitMix64 sign bit (`0` => `+1.0`, `1` => `-1.0`) matching `TNX_SPLITMIX_SIGN`.
pub fn splitmixSignBit(k: u64) u1 {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return @truncate(z & 1);
}

pub const table_words: usize = 512;

pub const sign_words: [table_words]u32 = blk: {
    @setEvalBranchQuota(2_000_000);
    var words: [table_words]u32 = @splat(0);
    for (0..table_words) |word_idx| {
        var acc: u32 = 0;
        const base_k: u64 = @as(u64, @intCast(word_idx)) * 32;
        for (0..32) |bit_idx| {
            const bit = splitmixSignBit(base_k + @as(u64, @intCast(bit_idx)));
            acc |= @as(u32, bit) << @as(u5, @intCast(bit_idx));
        }
        words[word_idx] = acc;
    }
    break :blk words;
};

const prefix_hdr =
    \\#ifndef TNX_SIGN_LUT_H
    \\#define TNX_SIGN_LUT_H
    \\constant uint32_t TNX_SIGN_BITS[512] = {
    \\
;

const suffix_hdr =
    \\};
    \\
    \\inline float tnx_splitmix_sign(size_t k_idx) {
    \\  if (k_idx < 16384u) {
    \\    return ((TNX_SIGN_BITS[k_idx >> 5] >> uint(k_idx & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
    \\  }
    \\  ulong z = ulong(k_idx) + 0x9E3779B97F4A7C15ul;
    \\  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    \\  z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    \\  z = z ^ (z >> 31);
    \\  return (z & 1ul) == 0ul ? 1.0f : -1.0f;
    \\}
    \\
    \\inline uint tnx_sign_mask8_lut(size_t k_aligned8) {
    \\  return (TNX_SIGN_BITS[k_aligned8 >> 5] >> uint(k_aligned8 & 31u)) & 0xFFu;
    \\}
    \\
    \\inline uint tnx_sign_mask8(size_t k_aligned8) {
    \\  if (k_aligned8 + 8u <= 16384u) {
    \\    return tnx_sign_mask8_lut(k_aligned8);
    \\  }
    \\  uint mask = 0u;
    \\  for (uint r = 0u; r < 8u; ++r) {
    \\    if (tnx_splitmix_sign(k_aligned8 + size_t(r)) < 0.0f) mask |= (1u << r);
    \\  }
    \\  return mask;
    \\}
    \\
    \\#define TNX_SPLITMIX_SIGN(k_idx_, out_sgn_) \
    \\  do { (out_sgn_) = tnx_splitmix_sign(size_t(k_idx_)); } while (0)
    \\#endif
    \\
;

const hex_digits = "0123456789ABCDEF";

pub const SIGN_LUT_HEADER: [:0]const u8 = blk: {
    @setEvalBranchQuota(2_000_000);
    // Each word renders as "0xXXXXXXXXu," (12 bytes) or "0xXXXXXXXXu\n" every 8 words.
    const per_word = 12;
    const body_len = table_words * per_word;
    const total_len = prefix_hdr.len + body_len + suffix_hdr.len;
    var buf: [total_len + 1]u8 = undefined;
    @memcpy(buf[0..prefix_hdr.len], prefix_hdr);
    var pos: usize = prefix_hdr.len;
    for (sign_words, 0..) |w, idx| {
        buf[pos] = '0';
        buf[pos + 1] = 'x';
        var shift: u6 = 32;
        for (0..8) |nib_idx| {
            shift -= 4;
            const nib: u4 = @truncate((w >> @as(u5, @intCast(shift))) & 0xF);
            buf[pos + 2 + nib_idx] = hex_digits[nib];
        }
        buf[pos + 10] = 'u';
        buf[pos + 11] = if (idx + 1 < table_words) ',' else '\n';
        pos += per_word;
    }
    @memcpy(buf[pos .. pos + suffix_hdr.len], suffix_hdr);
    buf[total_len] = 0;
    const final_buf = buf;
    break :blk final_buf[0..total_len :0];
};

test "sign_lut matches splitmixSignBit at boundary indices" {
    const check_idx = [_]usize{ 0, 1, 7, 8, 31, 32, 255, 256, 2047, 4096, 8191, 16383 };
    for (check_idx) |k| {
        const expected = splitmixSignBit(@intCast(k));
        const word = sign_words[k >> 5];
        const actual: u1 = @truncate((word >> @as(u5, @intCast(k & 31))) & 1);
        try std.testing.expectEqual(expected, actual);
    }
    try std.testing.expect(std.mem.indexOf(u8, SIGN_LUT_HEADER, "TNX_SIGN_BITS[512]") != null);
    try std.testing.expect(std.mem.indexOf(u8, SIGN_LUT_HEADER, "tnx_sign_mask8") != null);
}
