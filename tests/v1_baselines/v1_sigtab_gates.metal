// SPDX-License-Identifier: Apache-2.0
// BF16-specialized port of mlx-serve kit/{sigmoid_gate_mul,strided_sigmoid_gate_mul,swiglu,swiglu_joined}.metal
// (upstream template parameter `T` specialized to `bfloat`; identical arithmetic and rounding order).
// Used exclusively as 0-ULP GPU reference oracles for TurboNAX v2 composable sigtab graphs.

#include <metal_stdlib>
using namespace metal;

struct V1SigtabGateMulParams {
    uint n_elems;
    uint group_size;
};

kernel void v1_sigtab_sigmoid_gate_mul_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device const bfloat* sigtab [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant V1SigtabGateMulParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n_elems) return;
    bfloat sig = sigtab[as_type<ushort>(gate[i / p.group_size])];
    y[i] = x[i] * sig;
}

struct V1SigtabStridedGateMulParams {
    uint n_elems;
    uint d_dim;
    uint h_dim;
    uint s_dim;
    uint xs0, xs1, xs2, xs3;
    uint gs0, gs1, gs2, gs3;
};

kernel void v1_sigtab_strided_sigmoid_gate_mul_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* gate [[buffer(1)]],
    device const bfloat* sigtab [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant V1SigtabStridedGateMulParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n_elems) return;
    const uint D = p.d_dim, H = p.h_dim, S = p.s_dim;
    const uint d = i % D, h = (i / D) % H, sq = (i / (D * H)) % S, b = i / (D * H * S);
    const bfloat xv = x[ulong(b) * p.xs0 + ulong(sq) * p.xs1 + ulong(h) * p.xs2 + ulong(d) * p.xs3];
    const bfloat gv = gate[ulong(b) * p.gs0 + ulong(sq) * p.gs1 + ulong(h) * p.gs2 + ulong(d) * p.gs3];
    y[i] = xv * sigtab[as_type<ushort>(gv)];
}

struct V1SigtabSwigluParams {
    uint n_elems;
};

kernel void v1_sigtab_swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device const bfloat* sigtab [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant V1SigtabSwigluParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n_elems) return;
    bfloat g = gate[i];
    bfloat sig = sigtab[as_type<ushort>(g)];
    bfloat act = g * sig;
    y[i] = act * up[i];
}

struct V1SigtabSwigluJoinedParams {
    uint n_elems;
    uint f_dim;
};

kernel void v1_sigtab_swiglu_joined_bf16(
    device const bfloat* both [[buffer(0)]],
    device const bfloat* sigtab [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant V1SigtabSwigluJoinedParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n_elems) return;
    const uint r = i / p.f_dim, c = i % p.f_dim;
    bfloat g = both[ulong(r) * ulong(2u * p.f_dim) + ulong(c)];
    bfloat sig = sigtab[as_type<ushort>(g)];
    bfloat act = g * sig;
    y[i] = act * both[ulong(r) * ulong(2u * p.f_dim) + ulong(p.f_dim) + ulong(c)];
}
