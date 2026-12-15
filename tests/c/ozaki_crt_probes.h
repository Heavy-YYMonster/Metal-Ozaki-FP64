#pragma once

// Append only to the test library. The production shader bundle contains
// no probe entry points or test preprocessor options.
namespace shader_test {
inline constexpr char crt_probes[] = R"metal(
struct crt_integer_probe_result {
    uint16_t mag[OZAKI_MTL_MAX_LIMBS];
    int sign;
    int nmag;
    uint bits_lo;
    uint bits_hi;
};

kernel void crt_probe_integer(
    device const uint8_t *rem [[buffer(0)]],
    device const int32_t *scales [[buffer(1)]],
    device crt_integer_probe_result *out [[buffer(2)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= (uint)p.N) return;
    uint16_t mag[OZAKI_MTL_MAX_LIMBS + 2];
    int sign, nmag;
    crt_limb16_integer(rem, p, i, mag, sign, nmag);
    uint2 bits = limbs_to_f64_rne_u2(sign, mag, nmag, scales[i]);
    for (int l = 0; l < OZAKI_MTL_MAX_LIMBS; ++l) {
        out[i].mag[l] = l < nmag ? mag[l] : 0u;
    }
    out[i].sign = sign;
    out[i].nmag = nmag;
    out[i].bits_lo = bits.x;
    out[i].bits_hi = bits.y;
}

struct soft_f64_probe_case {
    uint32_t a_lo;
    uint32_t a_hi;
    uint32_t b_lo;
    uint32_t b_hi;
};

struct soft_f64_probe_result {
    uint32_t mul_lo;
    uint32_t mul_hi;
    uint32_t add_lo;
    uint32_t add_hi;
};

kernel void soft_f64_probe(
    device const soft_f64_probe_case *in_cases [[buffer(0)]],
    device soft_f64_probe_result *out [[buffer(1)]],
    constant uint32_t &count [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count) return;
    uint2 a = uint2(in_cases[i].a_lo, in_cases[i].a_hi);
    uint2 b = uint2(in_cases[i].b_lo, in_cases[i].b_hi);
    uint2 m = soft_f64_mul_u2(a, b);
    uint2 s = soft_f64_add_u2(a, b);
    out[i].mul_lo = m.x;
    out[i].mul_hi = m.y;
    out[i].add_lo = s.x;
    out[i].add_hi = s.y;
}

kernel void crt_probe_epilogue(
    device const uint8_t *rem [[buffer(0)]],
    device const int32_t *scales [[buffer(1)]],
    device uint2 *C_inout [[buffer(2)]],
    constant ozaki_mtl_crt_params_t &p [[buffer(3)]],
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= (uint)p.N) return;
    uint2 p_val = crt_scaled_product(rem, p, ep, i, scales[i]);
    size_t c_idx = (size_t)i * (size_t)ep.c_col_stride;
    if (ep.beta_kind == 0) {
        C_inout[c_idx] = p_val;
    } else {
        uint2 c_old = C_inout[c_idx];
        C_inout[c_idx] = apply_beta_u2(p_val, c_old, ep);
    }
}
)metal";
}
