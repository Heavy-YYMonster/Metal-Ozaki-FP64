#ifndef OZAKI_METAL_ZGEMM_DISPATCH_H
#define OZAKI_METAL_ZGEMM_DISPATCH_H

#include "ozaki_metal_zgemm_internal.h"
#include "ozaki_metal_layout.h"
#include "ozaki_metal_dispatch.h"

namespace ozaki_zgemm_host {

static constexpr int kZgemmNonFinite  = 1;
static constexpr int kZgemmImbalanced = 2;

using ZBlasLayout = ozaki::GemmLayout<ozaki_complex64_t>;

struct ResolvedZgemmOptions : ozaki::GemmDispatch<ozaki_complex64_t> {
    int raw_s;                  /* 0 or user-specified s */
    int s_2m;                   /* 1..22 when 2M applicable, else 0 */
    int s_4m;                   /* 1..24 for 4M explicit or imbalance fallback */
    int zgemm_algo;             /* AUTO=0, 2M=1, 4M=2 */
    int imbalance_delta_bits;
    int collect_timeline;
};

__attribute__((visibility("hidden"))) void z_init_info(ozaki_metal_zgemm_info_t *info);

__attribute__((visibility("hidden"))) bool z_resolve_options(
    const ozaki_metal_zgemm_options_t *options, ResolvedZgemmOptions &out);

__attribute__((visibility("hidden"))) int z_resolve_effective_swizzle(
    int supports_apple10, int requested_swizzle, bool has_explicit_swizzle,
    int M, int N, int tile_m, int tile_n);

__attribute__((visibility("hidden"))) int z_resolve_safe_k_block(int max_safe_k_block);

} // namespace ozaki_zgemm_host

#endif /* OZAKI_METAL_ZGEMM_DISPATCH_H */
