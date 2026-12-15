#ifndef OZAKI_METAL_DISPATCH_H
#define OZAKI_METAL_DISPATCH_H

#include "ozaki_cpu_blas.h"
#include "ozaki_metal.h"
#include "ozaki_metal_common.h"
#include "ozaki_zgemm.h"
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <strings.h>
#include <type_traits>

namespace __attribute__((visibility("hidden"))) ozaki {

inline bool parse_u64_env(const char *text, uint64_t &value) {
    if (!text || text[0] < '0' || text[0] > '9') return false;
    errno = 0;
    char *end = nullptr;
    auto parsed = strtoull(text, &end, 10);
    if (errno || *end) return false;
    value = parsed;
    return true;
}

inline bool parse_swizzle_env(const char *text, int &value) {
    uint64_t parsed;
    if (!parse_u64_env(text, parsed) || parsed > 4) return false;
    value = static_cast<int>(parsed);
    return true;
}

inline int default_swizzle(bool apple10, int m, int n, int tile_m, int tile_n) {
    return apple10 && m >= 4 * tile_m && n >= 4 * tile_n && (m >= 1024 || n >= 1024) ? 2 : 0;
}

template<class T>
struct GemmDispatch {
    static constexpr bool real = std::is_same_v<T, double>;
    ozaki_scale_mode_t scale_mode;
    ozaki_crt_mode_t crt_mode;
    int requested_backend;
    int cpu_fallback_backend;
    int tile_swizzle_log2;
    bool has_explicit_swizzle;
    uint64_t auto_min_flops;

    static bool cpu_backend(int id) {
        return id == OZAKI_BACKEND_CPU_NEON || id == OZAKI_BACKEND_ACCELERATE ||
               id == OZAKI_BACKEND_OPENBLAS || id == OZAKI_BACKEND_CPU_SME_NEON;
    }

    static int preference(const char *key, bool cpu_only) {
        const char *value = getenv(key);
        if (!value || !*value) return OZAKI_BACKEND_AUTO;
        if (!cpu_only && !strcasecmp(value, "auto")) return OZAKI_BACKEND_AUTO;
        if (!cpu_only && !strcasecmp(value, "metal")) return OZAKI_BACKEND_METAL;
        if (!strcasecmp(value, "cpu_neon")) return OZAKI_BACKEND_CPU_NEON;
        if (!strcasecmp(value, "accelerate")) return OZAKI_BACKEND_ACCELERATE;
        if (!strcasecmp(value, "openblas")) return OZAKI_BACKEND_OPENBLAS;
        if (!strcasecmp(value, "sme_neon")) return OZAKI_BACKEND_CPU_SME_NEON;
        return -1;
    }

    template<class Options>
    bool resolve(const Options &opt) {
        if (opt.s < 0 || opt.s > OZAKI_MAX_MODULI ||
            (opt.scale_mode != OZAKI_SCALE_FAST && opt.scale_mode != OZAKI_SCALE_ACCU) ||
            opt.crt_mode < OZAKI_CRT_EXACT_INT || opt.crt_mode > OZAKI_CRT_LIMB16 ||
            (opt.backend != OZAKI_BACKEND_AUTO && opt.backend != OZAKI_BACKEND_METAL &&
             !cpu_backend(opt.backend)) ||
            (opt.cpu_fallback_backend && !cpu_backend(opt.cpu_fallback_backend)) ||
            opt.tile_swizzle_log2 < 0 || opt.tile_swizzle_log2 > 4 ||
            opt.collect_timeline < OZAKI_METAL_TIMELINE_OFF ||
            opt.collect_timeline > OZAKI_METAL_TIMELINE_FUSED) return false;
        scale_mode = static_cast<ozaki_scale_mode_t>(opt.scale_mode);
        crt_mode = static_cast<ozaki_crt_mode_t>(opt.crt_mode);
        requested_backend = opt.backend ? opt.backend : preference("OZAKI_BACKEND", false);
        cpu_fallback_backend = opt.cpu_fallback_backend ? opt.cpu_fallback_backend : OZAKI_BACKEND_CPU_NEON;
        tile_swizzle_log2 = opt.tile_swizzle_log2;
        has_explicit_swizzle = tile_swizzle_log2 != 0;
        auto_min_flops = opt.auto_min_flops;
        if (requested_backend < 0 ||
            (requested_backend == OZAKI_BACKEND_CPU_SME_NEON && !ozaki_cpu_sme_neon_available())) return false;
        if (requested_backend == OZAKI_BACKEND_AUTO) {
            if (!opt.cpu_fallback_backend) {
                int id = preference("OZAKI_AUTO_FALLBACK_CPU", true);
                if (id < 0) return false;
                if (id == OZAKI_BACKEND_CPU_SME_NEON && !ozaki_cpu_sme_neon_available()) id = OZAKI_BACKEND_AUTO;
                if (id == OZAKI_BACKEND_AUTO) {
                    id = real ? ozaki_cpu_resolve_auto_backend(0) : ozaki_cpu_resolve_auto_zgemm_backend();
                }
                cpu_fallback_backend = id;
            } else if (cpu_fallback_backend == OZAKI_BACKEND_CPU_SME_NEON && !ozaki_cpu_sme_neon_available()) {
                return false;
            }
            if (!auto_min_flops) {
                const char *text = getenv("OZAKI_AUTO_MIN_FLOPS");
                if (text && *text && !parse_u64_env(text, auto_min_flops)) return false;
            }
        }
        if (!has_explicit_swizzle && (requested_backend == OZAKI_BACKEND_AUTO ||
                                     requested_backend == OZAKI_BACKEND_METAL)) {
            const char *text = getenv("OZAKI_TILE_SWIZZLE_LOG2");
            if (text && *text) {
                if (!parse_swizzle_env(text, tile_swizzle_log2)) return false;
                has_explicit_swizzle = true;
            }
        }
        return true;
    }

    bool auto_metal(bool apple10, int m, int n, int k, int count = 1) const {
        if (!apple10 && !auto_min_flops) return false;
        if (m <= 0 || n <= 0 || k <= 0 || count <= 0) return false;
        const uint64_t threshold = auto_min_flops ? auto_min_flops : 2ULL * 512 * 512 * 512;
        const __uint128_t work = static_cast<__uint128_t>(real ? 2 : 8) * m * n * k * count;
        return work >= threshold;
    }

    static bool finite(T x) {
        if constexpr (real) return std::isfinite(x);
        else return std::isfinite(x.re) && std::isfinite(x.im);
    }

    int target(bool apple10, int m, int n, int k, T alpha, T beta, bool &nonfinite) const {
        nonfinite = false;
        if (requested_backend != OZAKI_BACKEND_AUTO) return requested_backend;
        nonfinite = !finite(alpha) || !finite(beta);
        return !nonfinite && auto_metal(apple10, m, n, k) ? OZAKI_BACKEND_METAL : cpu_fallback_backend;
    }

    static bool available(int id) {
        if (id == OZAKI_BACKEND_CPU_SME_NEON) return ozaki_cpu_sme_neon_available();
        if (id == OZAKI_BACKEND_ACCELERATE)
            return real ? ozaki_cpu_accelerate_available() : ozaki_cpu_accelerate_has_zgemm();
        if (id == OZAKI_BACKEND_OPENBLAS)
            return real ? ozaki_cpu_openblas_available() : ozaki_cpu_openblas_has_zgemm();
        return true;
    }

    static int call_cpu(int id, int order, int ta, int tb, int m, int n, int k,
                        T alpha, const T *a, int lda, const T *b, int ldb, T beta, T *c, int ldc) {
        auto call = [&](auto dgemm, auto zgemm) {
            if constexpr (real) return dgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            else return zgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        };
        switch (id) {
            case OZAKI_BACKEND_CPU_NEON: return call(ozaki_cpu_neon_dgemm, ozaki_cpu_neon_zgemm);
            case OZAKI_BACKEND_CPU_SME_NEON: return call(ozaki_cpu_sme_neon_dgemm, ozaki_sme_neon_zgemm);
            case OZAKI_BACKEND_ACCELERATE: return call(ozaki_cpu_accelerate_dgemm, ozaki_cpu_accelerate_zgemm);
            case OZAKI_BACKEND_OPENBLAS: return call(ozaki_cpu_openblas_dgemm, ozaki_cpu_openblas_zgemm);
            default: return -1;
        }
    }

    using Info = std::conditional_t<real, ozaki_metal_gemm_info_t, ozaki_metal_zgemm_info_t>;
    int run_cpu(int order, int ta, int tb, int m, int n, int k,
                T alpha, const T *a, int lda, const T *b, int ldb, T beta, T *c, int ldc,
                bool nonfinite, uint64_t start, Info *info) const {
        int id = requested_backend == OZAKI_BACKEND_AUTO ? cpu_fallback_backend : requested_backend;
        // Explicit Metal only reaches the CPU for a zero product (scale C).
        if (id == OZAKI_BACKEND_METAL) id = OZAKI_BACKEND_CPU_NEON;
        if (!available(id)) return -1;
        const int rc = call_cpu(id, order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        if (!rc && info) {
            info->profile.native_total_ms = ozaki_mtl_ns_to_ms(ozaki_mtl_now_ns() - start);
            info->actual_backend = id;
            info->precision_semantics = OZAKI_PRECISION_NATIVE_FP64;
            info->actual_s = 0;
            info->fell_back_nonfinite = nonfinite;
            if constexpr (!real) {
                info->actual_zgemm_algo = 0;
                info->fell_back_imbalance = 0;
            }
        }
        return rc;
    }
};

} // namespace ozaki
#endif
