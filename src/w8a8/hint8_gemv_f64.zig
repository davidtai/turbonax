//! The float64 reference of the HINT8 decode GEMV (`hint8_gemv.zig`): the H<h> rotation in f64, the rotated
//! product of an activation and a HINT8 weight, and the test data. MLX-free: `zig build test` runs its oracle test,
//! and the GPU suite (`hint8_gemv_test.zig`) compares the kernels against `computeF64Ref`.

const std = @import("std");
const bf64 = @import("w8a8_block_f64.zig");

fn fwht64(row: []f64, h: u32) void {
    const hh: usize = h;
    var base: usize = 0;
    while (base < row.len) : (base += hh) {
        const blk = row[base..][0..hh];
        var bit: usize = 1;
        while (bit < hh) : (bit <<= 1) {
            for (0..hh) |idx| {
                if (idx & bit != 0) continue;
                const p = blk[idx];
                const r = blk[idx + bit];
                blk[idx] = p + r;
                blk[idx + bit] = p - r;
            }
        }
    }
    const c = 1.0 / @sqrt(@as(f64, @floatFromInt(h)));
    for (row) |*v| v.* *= c;
}

/// Forward H_h * D in float64.
fn rotateRowF64(row: []f64, h: u32, with_signs: bool) void {
    if (with_signs) {
        for (row, 0..) |*v, idx| v.* *= bf64.sign(idx);
    }
    fwht64(row, h);
}

/// Inverse (H_h * D)^T = D * H_h in float64.
fn unrotateRowF64(row: []f64, h: u32) void {
    fwht64(row, h);
    for (row, 0..) |*v, idx| v.* *= bf64.sign(idx);
}

/// Fills `buf` with normal values, each rounded to bf16 (nearest even) when `as_bf16`.
pub fn fillNormalBf16F32(buf: []f32, seed: u64, as_bf16: bool) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| {
        const val = rng.floatNorm(f32);
        v.* = if (as_bf16) bf64.roundOut(.bf16, val) else val;
    }
}

/// The f64 product of each output (`ref`) and the sum of its terms' magnitudes (`mag`, the error bound's scale).
pub const RefVals = struct {
    ref: []f64,
    mag: []f64,

    pub fn deinit(rv: *RefVals, a: std.mem.Allocator) void {
        a.free(rv.ref);
        a.free(rv.mag);
    }
};

/// `x_vals` [m, K] rotated by `f`'s H<h> in f64, times the HINT8 weight `wq` [N, K] with its scales, in f64.
pub fn computeF64Ref(a: std.mem.Allocator, f: bf64.Format, x_vals: []const f32, m: usize, wq: *const bf64.Quant) !RefVals {
    const k = wq.k;
    const n = wq.rows;
    const ref = try a.alloc(f64, m * n);
    errdefer a.free(ref);
    const mag = try a.alloc(f64, m * n);
    errdefer a.free(mag);
    const x_rot = try a.alloc(f64, m * k);
    defer a.free(x_rot);
    for (0..m) |mi| {
        const dst = x_rot[mi * k ..][0..k];
        const src = x_vals[mi * k ..][0..k];
        for (dst, src) |*d, v| d.* = v;
        rotateRowF64(dst, f.h, true);
    }
    const nb = wq.nb;
    const bsize = wq.b;
    const V = 8;
    for (0..m) |mi| {
        const xr = x_rot[mi * k ..][0..k];
        for (0..n) |ni| {
            const wr = wq.q[ni * k ..][0..k];
            var acc: f64 = 0;
            var msum: f64 = 0;
            for (0..nb) |bi| {
                const ws_val: f64 = wq.scaleAt(ni, bi);
                var bacc: @Vector(V, f64) = @splat(0);
                var bmag: @Vector(V, f64) = @splat(0);
                var c: usize = 0;
                const off = bi * bsize;
                while (c + V <= bsize) : (c += V) {
                    const xv: @Vector(V, f64) = xr[off + c ..][0..V].*;
                    const qv: @Vector(V, i8) = wr[off + c ..][0..V].*;
                    var wv: @Vector(V, f64) = undefined;
                    inline for (0..V) |vi| wv[vi] = @floatFromInt(qv[vi]);
                    const prod = xv * wv;
                    bacc += prod;
                    bmag += @abs(prod);
                }
                acc += @reduce(.Add, bacc) * ws_val;
                msum += @reduce(.Add, bmag) * @abs(ws_val);
            }
            ref[mi * n + ni] = acc;
            mag[mi * n + ni] = msum;
        }
    }
    return .{ .ref = ref, .mag = mag };
}

/// The relative L2 distance of `got` from `ref`.
pub fn relL2(got: []const f64, ref: []const f64) f64 {
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (got, ref) |g, r| {
        const d = g - r;
        err_sq += d * d;
        ref_sq += r * r;
    }
    return if (ref_sq > 0) @sqrt(err_sq / ref_sq) else @sqrt(err_sq);
}

test "hint8_gemv: the f64 reference equals the unrotated dequantized product, the f32 rotation stays within 1e-5 of it, and planted sign, scale and K-index errors fail" {
    const ta = std.testing.allocator;
    const ks = [_]usize{ 64, 128, 256, 1152, 2304, 3072 };
    const m: usize = 4;
    const n: usize = 8;

    for (ks, 0..) |k, ki| {
        const f = bf64.Format.hint8(k) orelse return error.InvalidHint8K;
        const x_vals = try ta.alloc(f32, m * k);
        defer ta.free(x_vals);
        const w_orig = try ta.alloc(f32, n * k);
        defer ta.free(w_orig);
        fillNormalBf16F32(x_vals, 0xA100 + ki, true);
        fillNormalBf16F32(w_orig, 0xB200 + ki, false);

        var wq = try bf64.quantize(ta, f, .w, w_orig, n, k, true);
        defer wq.deinit(ta);

        // Unrotated dequantized weight in f64: D * H_h * (s_w * q_w).
        const w_deq = try ta.alloc(f64, n * k);
        defer ta.free(w_deq);
        for (0..n) |ni| {
            const row_deq = w_deq[ni * k ..][0..k];
            for (0..k) |ci| {
                const bi = ci / wq.b;
                row_deq[ci] = @as(f64, @floatFromInt(wq.q[ni * k + ci])) * wq.scaleAt(ni, bi);
            }
            unrotateRowF64(row_deq, f.h);
        }

        const dot_unrot = try ta.alloc(f64, m * n);
        defer ta.free(dot_unrot);
        const dot_orig = try ta.alloc(f64, m * n);
        defer ta.free(dot_orig);
        for (0..m) |mi| {
            for (0..n) |ni| {
                var s_deq: f64 = 0;
                var s_orig: f64 = 0;
                for (0..k) |ci| {
                    const xv: f64 = x_vals[mi * k + ci];
                    s_deq += xv * w_deq[ni * k + ci];
                    s_orig += xv * @as(f64, w_orig[ni * k + ci]);
                }
                dot_unrot[mi * n + ni] = s_deq;
                dot_orig[mi * n + ni] = s_orig;
            }
        }

        // Exact f64 rotated dot product: (H_h D x) . (s_w * q_w).
        var rv_f64 = try computeF64Ref(ta, f, x_vals, m, &wq);
        defer rv_f64.deinit(ta);
        try std.testing.expect(relL2(rv_f64.ref, dot_unrot) < 1e-12);

        // f32 rotated dot product (matching kernel's f32 rotation precision).
        const dot_rot_f32 = try ta.alloc(f64, m * n);
        defer ta.free(dot_rot_f32);
        const x_rot32 = try ta.alloc(f32, k);
        defer ta.free(x_rot32);
        for (0..m) |mi| {
            @memcpy(x_rot32, x_vals[mi * k ..][0..k]);
            bf64.rotateRow(x_rot32, f.h);
            for (0..n) |ni| {
                var acc: f64 = 0;
                for (0..wq.nb) |bi| {
                    var bsum: f64 = 0;
                    const off = bi * wq.b;
                    for (0..wq.b) |ci| {
                        bsum += @as(f64, x_rot32[off + ci]) * @as(f64, @floatFromInt(wq.q[ni * k + off + ci]));
                    }
                    acc += bsum * wq.scaleAt(ni, bi);
                }
                dot_rot_f32[mi * n + ni] = acc;
            }
        }
        try std.testing.expect(relL2(dot_rot_f32, dot_unrot) < 1e-5);
        try std.testing.expect(relL2(dot_rot_f32, dot_orig) < 0.02);

        // Planted corruptions at K = 2304 (block-scaled) and K = 128 (row-scaled).
        if (k == 2304 or k == 128) {
            const bad = try ta.alloc(f64, m * n);
            defer ta.free(bad);

            // 1. Planted sign corruption: drop splitmix64 signs on x rotation.
            const x_nosign = try ta.alloc(f64, k);
            defer ta.free(x_nosign);
            for (0..m) |mi| {
                for (0..k) |ci| x_nosign[ci] = x_vals[mi * k + ci];
                rotateRowF64(x_nosign, f.h, false);
                for (0..n) |ni| {
                    var acc: f64 = 0;
                    for (0..wq.nb) |bi| {
                        var bsum: f64 = 0;
                        const off = bi * wq.b;
                        for (0..wq.b) |ci| bsum += x_nosign[off + ci] * @as(f64, @floatFromInt(wq.q[ni * k + off + ci]));
                        acc += bsum * wq.scaleAt(ni, bi);
                    }
                    bad[mi * n + ni] = acc;
                }
            }
            try std.testing.expect(relL2(bad, dot_unrot) > 0.5);

            // 2. Planted scale corruption: wrong block / row scale index.
            for (0..m) |mi| {
                for (0..k) |ci| x_nosign[ci] = x_vals[mi * k + ci];
                rotateRowF64(x_nosign, f.h, true);
                for (0..n) |ni| {
                    var acc: f64 = 0;
                    for (0..wq.nb) |bi| {
                        var bsum: f64 = 0;
                        const off = bi * wq.b;
                        for (0..wq.b) |ci| bsum += x_nosign[off + ci] * @as(f64, @floatFromInt(wq.q[ni * k + off + ci]));
                        const wrong_s = if (wq.nb > 1) wq.scaleAt(ni, (bi + 1) % wq.nb) else wq.scaleAt((ni + 1) % n, 0);
                        acc += bsum * wrong_s;
                    }
                    bad[mi * n + ni] = acc;
                }
            }
            try std.testing.expect(relL2(bad, dot_unrot) > 0.1);

            // 3. Planted off-by-one corruption in wq K indexing.
            for (0..m) |mi| {
                for (0..k) |ci| x_nosign[ci] = x_vals[mi * k + ci];
                rotateRowF64(x_nosign, f.h, true);
                for (0..n) |ni| {
                    var acc: f64 = 0;
                    for (0..wq.nb) |bi| {
                        var bsum: f64 = 0;
                        const off = bi * wq.b;
                        for (0..wq.b) |ci| {
                            const shifted = (off + ci + 1) % k;
                            bsum += x_nosign[off + ci] * @as(f64, @floatFromInt(wq.q[ni * k + shifted]));
                        }
                        acc += bsum * wq.scaleAt(ni, bi);
                    }
                    bad[mi * n + ni] = acc;
                }
            }
            try std.testing.expect(relL2(bad, dot_unrot) > 0.5);
        }
    }
}
