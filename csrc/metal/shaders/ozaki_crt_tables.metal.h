#ifndef OZAKI_CRT_TABLES_METAL_H
#define OZAKI_CRT_TABLES_METAL_H

// Fixed CRT tables are compiled from the same modulus order as the host.
// The general kernels still take per-call tables for custom moduli.
constant constexpr uint kRealModuli[24] = {
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211,
    199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149
};
constant constexpr int kZ2mEncMi18[18] = {
    241, 233, 229, 221, 205, 197, 193, 181, 173, 157, 149, 137, 113, 109, 101, 97, 89, 73
};
constant constexpr uint kZ2mEncRt18[18] = {
    64, 89, 107, 21, 32, 14, 81, 19, 80, 28, 44, 37, 15, 33, 10, 22, 34, 27
};

namespace fixed_crt {

// These compile-time checks also guarantee that every inverse below exists.
template <bool Gaussian>
constexpr bool valid_moduli() {
    constexpr int count = Gaussian ? 18 : 24;
    for (int i = 0; i < count; ++i) {
        uint m = Gaussian ? uint(kZ2mEncMi18[i]) : kRealModuli[i];
        if (m < 2 || m > 256) return false;
        if constexpr (Gaussian) {
            uint r = kZ2mEncRt18[i];
            if (m % 4 != 1 || r >= m || (r * r + 1) % m) return false;
        }
        for (int j = 0; j < i; ++j) {
            uint a = m, b = Gaussian ? uint(kZ2mEncMi18[j]) : kRealModuli[j];
            while (b) {
                uint rem = a % b;
                a = b;
                b = rem;
            }
            if (a != 1) return false;
        }
    }
    return true;
}
static_assert(valid_moduli<false>() && valid_moduli<true>(), "invalid fixed CRT basis");

// Each factor is at most 256. Multiplication and long division both fit in 24 bits.
template <int S>
struct Product {
    uint digit[(S + 1) / 2];
    int used;
};

template <int S, bool Gaussian>
constexpr Product<S> product() {
    static_assert(S >= 8 && S <= (Gaussian ? 18 : 24), "unsupported CRT modulus count");
    Product<S> out = {{1}, 1};
    for (int i = 0; i < S; ++i) {
        uint m = Gaussian ? uint(kZ2mEncMi18[i]) : kRealModuli[i];
        uint carry = 0;
        for (int j = 0; j < out.used; ++j) {
            uint p = m * out.digit[j] + carry;
            out.digit[j] = p & 0xffffu;
            carry = p >> 16;
        }
        if (carry) out.digit[out.used++] = carry;
    }
    return out;
}

template <int S, bool Gaussian>
constant constexpr auto modulus = product<S, Gaussian>();

template <int S, int Limbs>
struct Weights {
    uint digit[S][Limbs];
    float quotient[S];
};

// M_i = M / m_i. Absorb 1/2 or 1/(2r_i) in the Gaussian residues before
// forming W_i = M_i * y_i and q_i = y_i / m_i. This also works for composite m_i.
template <int S, bool Gaussian, bool Imaginary>
constexpr auto weights() {
    constexpr int limbs = modulus<S, Gaussian>.used;
    Weights<S, limbs> out = {};
    for (int i = 0; i < S; ++i) {
        uint m = Gaussian ? uint(kZ2mEncMi18[i]) : kRealModuli[i];
        uint rem = 0, residue = 0;
        for (int j = limbs - 1; j >= 0; --j) {
            uint x = (rem << 16) | modulus<S, Gaussian>.digit[j];
            out.digit[i][j] = x / m;
            rem = x % m;
            residue = ((residue << 16) | out.digit[i][j]) % m;
        }
        if constexpr (Gaussian) residue = residue * 2 * (Imaginary ? kZ2mEncRt18[i] : 1) % m;
        uint y = 1;
        while (y * residue % m != 1) ++y;
        out.quotient[i] = float(y) / float(m);
        uint carry = 0;
        for (int j = 0; j < limbs; ++j) {
            uint p = y * out.digit[i][j] + carry;
            out.digit[i][j] = p & 0xffffu;
            carry = p >> 16;
        }
    }
    return out;
}

template <int S, bool Gaussian, bool Imaginary = false>
constant constexpr auto basis = weights<S, Gaussian, Imaginary>();

template <int S, bool Gaussian>
struct Tables {
    enum { moduli = S, limbs = modulus<S, Gaussian>.used, gaussian = Gaussian };

    template <int Limb>
    static int modulus_limb() { return int(modulus<S, Gaussian>.digit[Limb]); }
    template <int Word>
    static uint modulus_word() {
        uint lo = modulus_limb<2 * Word>();
        if constexpr (2 * Word + 1 < limbs) lo |= uint(modulus_limb<2 * Word + 1>()) << 16;
        return lo;
    }
    template <int Word>
    static uint half_word() {
        uint hi = modulus_word<Word>() >> 1;
        if constexpr (2 * Word + 2 < limbs) hi |= modulus_word<Word + 1>() << 31;
        return hi;
    }

    template <int Limb>
    static uint weight(int i) { return basis<S, Gaussian>.digit[i][Limb]; }
    static float quotient_weight(int i) { return basis<S, Gaussian>.quotient[i]; }

    template <int Limb>
    static uint weight_im(int i) { return basis<S, Gaussian, true>.digit[i][Limb]; }
    static float quotient_im(int i) { return basis<S, Gaussian, true>.quotient[i]; }
};

} // namespace fixed_crt

template <int S>
using CrtTables = fixed_crt::Tables<S, false>;

template <int S>
using Z2mCrtTables = fixed_crt::Tables<S, true>;

#endif
