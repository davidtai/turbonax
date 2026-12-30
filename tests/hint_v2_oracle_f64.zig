// SPDX-License-Identifier: Apache-2.0
//! Independent `f64` oracle for HINT v2 (`HalfBitsShiftLut.table()` in
//! `tools/quantize/formats/formula_lut.py:90-104` at `#301` commit
//! `35d5dd3dabb5dcc3001371d6df5c957e33297681`). Shared by `gpu_moe_unified_parity_gate.zig`
//! and `gpu_hint4v2_prompt_parity_gate.zig` so there is one single oracle implementation.

/// Independent f64 port of `HalfBitsShiftLut.table()`, deriving levels strictly from integer
/// spec parameters (`bits`, `step`, `off`, `b_off`, `dm_bp`) rather than `kScale`/`kShift`,
/// and asserting the `1e-4` non-tie margin before round-to-nearest-even (`np.rint`).
pub fn cpuHalfBitsShiftTableF64(
    bits: u32,
    step: u16,
    off: u16,
    b_off: usize,
    dm_bp: usize,
    sel: usize,
    code: usize,
) !i8 {
    const n_mag: usize = @as(usize, 1) << @intCast(bits - 1);
    const mag: usize = code & (n_mag - 1);
    const neg: bool = (code & n_mag) != 0;
    const h_max: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @intCast((n_mag - 1) * step + off)))));
    const h_mag: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @intCast(mag * step + off)))));
    const u: f64 = (if (neg) -h_mag else h_mag) / h_max;
    const m: f64 = @floatFromInt(sel & 0xF);
    const k: f64 = @floatFromInt(sel >> 4);
    const dm: f64 = @as(f64, @floatFromInt(dm_bp)) / 100.0;
    const s: f64 = (m + @as(f64, @floatFromInt(b_off))) / (15.0 + @as(f64, @floatFromInt(b_off)));
    const d: f64 = dm * (2.0 * k - 15.0) / 15.0;
    const x: f64 = (s * u + d) * (126.8 / (1.0 + dm));
    const frac: f64 = x - @floor(x);
    if (@abs(frac - 0.5) < 1e-4) return error.NearRoundingTie;
    return @intFromFloat(@round(x));
}
