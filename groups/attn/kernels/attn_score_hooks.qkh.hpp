// SPDX-License-Identifier: Apache-2.0
// Composable score-masking and verify-tree physical-slot resolution KGDAG hooks for `groups/attn/`.
// Assembled after `qs_kernel.h` and `attn_tiles.qkh.hpp` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_SCORE_HOOKS_QKH_HPP
#define TNX_ATTN_SCORE_HOOKS_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__)
/// Single owner of the causal + sliding-window key-visibility range and score masking rule.
struct AttnCausalWindowMask {
    struct VisibleRange {
        int lo;
        int hi;
    };

    static QS_DEVICE QS_FORCEINLINE VisibleRange visible_range(
        int q_pos, int k_start, int k_end, bool do_causal, int window
    ) {
        const int hi = (do_causal && q_pos + 1 < k_end) ? (q_pos + 1) : k_end;
        const int lo = (window > 0 && q_pos - window + 1 > k_start) ? (q_pos - window + 1) : k_start;
        return { lo, hi };
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(
        float score, int q_pos, int k_pos, bool do_causal, int window
    ) {
        const VisibleRange vr = visible_range(q_pos, k_pos, k_pos + 1, do_causal, window);
        return (vr.lo < vr.hi) ? score : metal::numeric_limits<float>::lowest();
    }
};
#endif

/// BF16-typed causal + optional sliding-window score hook.
struct AttnCausalWindowScoreBf16Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    using VisibleRange = AttnCausalWindowMask::VisibleRange;

    static QS_DEVICE QS_FORCEINLINE VisibleRange visible_range(
        int q_pos, int k_start, int k_end, bool do_causal, int window
    ) {
        return AttnCausalWindowMask::visible_range(q_pos, k_start, k_end, do_causal, window);
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(
        float score, int q_pos, int k_pos, bool do_causal, int window
    ) {
        return AttnCausalWindowMask::mask_score(score, q_pos, k_pos, do_causal, window);
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(float score, int q_pos, int k_pos, int window) {
        return AttnCausalWindowMask::mask_score(score, q_pos, k_pos, true, window);
    }
#endif
};

/// FP16-typed causal + optional sliding-window score hook.
struct AttnCausalWindowScoreF16Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    using VisibleRange = AttnCausalWindowMask::VisibleRange;

    static QS_DEVICE QS_FORCEINLINE VisibleRange visible_range(
        int q_pos, int k_start, int k_end, bool do_causal, int window
    ) {
        return AttnCausalWindowMask::visible_range(q_pos, k_start, k_end, do_causal, window);
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(
        float score, int q_pos, int k_pos, bool do_causal, int window
    ) {
        return AttnCausalWindowMask::mask_score(score, q_pos, k_pos, do_causal, window);
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(float score, int q_pos, int k_pos, int window) {
        return AttnCausalWindowMask::mask_score(score, q_pos, k_pos, true, window);
    }
#endif
};

/// INT8-typed causal + optional sliding-window score hook for INT8 Q/K attention cores.
struct AttnCausalWindowScoreI8Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    using VisibleRange = AttnCausalWindowMask::VisibleRange;

    static QS_DEVICE QS_FORCEINLINE VisibleRange visible_range(
        int q_pos, int k_start, int k_end, bool do_causal, int window
    ) {
        return AttnCausalWindowMask::visible_range(q_pos, k_start, k_end, do_causal, window);
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(
        float score, int q_pos, int k_pos, bool do_causal, int window
    ) {
        return AttnCausalWindowMask::mask_score(score, q_pos, k_pos, do_causal, window);
    }

    static QS_DEVICE QS_FORCEINLINE float mask_score(float score, int q_pos, int k_pos, int window) {
        return AttnCausalWindowMask::mask_score(score, q_pos, k_pos, true, window);
    }
#endif
};

/// Physical key-slot resolver for committed prefix + speculative verify-tree paths.
struct AttnTreePathResolverHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return x;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE int resolve(
        int logical_k,
        int committed_prefix,
        int nmax,
        uint node,
        int max_depth,
        const device int* paths
    ) {
        if (logical_k < committed_prefix) return logical_k;
        if (logical_k < nmax) {
            const int rel = logical_k - committed_prefix;
            if (rel < max_depth) return committed_prefix + paths[int(node) * max_depth + rel];
        }
        return -1;
    }
#endif
};

} // namespace qs_hooks

#endif // TNX_ATTN_SCORE_HOOKS_QKH_HPP
