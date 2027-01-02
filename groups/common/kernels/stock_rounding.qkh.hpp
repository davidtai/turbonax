// SPDX-License-Identifier: Apache-2.0
// The one owner of the rounding points that Qwen4's stock model has (`QsStockRounding`):
// oMLX `qwen4_exp/language.py` on MLX 0.33.0.
//
//   1. `norm`:          bf16(x * inv * (add + w)), one rounding, the scale in F32.
//                       `add` is 1 for a weight as stored, 0 for a weight that already holds 1 + w.
//   2. `sigmoid_f32`:   MLX's sigmoid of an F32 value; the caller rounds after its own product.
//   3. `sigmoid_steps`: MLX's `Sigmoid<bfloat>`, rounded to BF16 after each step.
//
// A kernel that needs one of them calls it here and does not repeat the arithmetic.

#ifndef QS_COMMON_STOCK_ROUNDING_QKH_HPP
#define QS_COMMON_STOCK_ROUNDING_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsStockRounding {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE bfloat norm(float x, float inv, bfloat w, float add) {
        return bfloat((x * inv) * (add + float(w)));
    }

    static QS_DEVICE QS_FORCEINLINE float sigmoid_f32(float x) {
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
        return (x < 0.0f) ? y : (1.0f - y);
    }

    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_steps(bfloat x) {
        const bfloat ex = bfloat(metal::precise::exp(metal::fabs(float(x))));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat y = bfloat(metal::precise::divide(1.0f, float(den)));
        return (float(x) < 0.0f) ? y : bfloat(1.0f - float(y));
    }
#endif
};

} // namespace qs_hooks

#endif // QS_COMMON_STOCK_ROUNDING_QKH_HPP
