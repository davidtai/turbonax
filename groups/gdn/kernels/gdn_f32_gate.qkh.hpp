// SPDX-License-Identifier: Apache-2.0
// Single-owner exact F32 GDN decay gate and BF16 sigmoid helpers shared by
// `GdnOq4eDecodeStepCore` and opt-in `GdnWyPrepV6Core` (`GateF32=true`).
//
// Computes `g = exp(-(exp(a_log) * softplus_f32_exact(a + dt_bias)))` where
// `softplus_f32_exact(apd)` guards `precise::exp(apd) == +Inf` (`apd > ~88.72`)
// by returning `apd` instead of letting `log1p_exact(+Inf)` produce NaN.
// Helpers live inside a struct so unused callers (`GateF32 == false`) emit zero
// `-Wunneeded-internal-declaration` warnings and 0-byte LLVM AIR diff.

#ifndef QS_GDN_F32_GATE_QKH_HPP
#define QS_GDN_F32_GATE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_gdn_f32_gate {

#if defined(__METAL_VERSION__)
struct Helpers {
    // Exact F32 log1p matching reference (`metal::log` + `precise::divide` keeps `.fast`-mode
    // callers on IEEE `fdiv` while staying 0-bit identical to safe-math `metal::log(xp1) / (xp1 - 1.0f)`).
    static QS_DEVICE QS_FORCEINLINE float log1p_exact(float x) {
        const float xp1 = 1.0f + x;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * metal::precise::divide(metal::log(xp1), xp1 - 1.0f);
    }

    // Overflow-safe exact F32 softplus: bit-identical to `log1p_exact(precise::exp(apd))`
    // for all finite `exp(apd)` (`apd <= ~88.72`), and returns `apd` when `precise::exp(apd)`
    // overflows to `+Inf` (`0x7F800000u`), preventing `(+Inf)/(+Inf) -> NaN` state poisoning.
    static QS_DEVICE QS_FORCEINLINE float softplus_f32_exact(float apd) {
        const float e = metal::precise::exp(apd);
        return (as_type<uint>(e) == 0x7F800000u) ? apd : log1p_exact(e);
    }

    // Exact BF16 sigmoid (`precise::exp`/`precise::divide` keep `.fast`-mode callers exact).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_exact_bf16(bfloat x) {
        const bfloat ax = bfloat(metal::fabs(float(x)));
        const bfloat ex = bfloat(metal::precise::exp(float(ax)));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat y = bfloat(metal::precise::divide(1.0f, float(den)));
        return (float(x) < 0.0f) ? y : bfloat(1.0f - float(y));
    }
};
#endif

} // namespace qs_gdn_f32_gate

#endif // QS_GDN_F32_GATE_QKH_HPP
