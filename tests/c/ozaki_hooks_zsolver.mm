#ifndef OZAKI_ENABLE_TEST_HOOKS
#error "Solver test hooks require OZAKI_ENABLE_TEST_HOOKS"
#endif

#include "ozaki_metal_solver_workspace.h"

using namespace ozaki_metal_solver_detail;

uint64_t ozaki_zsolver_cached_workspace_bytes_for_test(void) {
    std::lock_guard<std::mutex> lock(g_zir_work_cache.mu);
    return g_zir_work_cache.cached_bytes;
}

extern "C" void ozaki_zsolver_fp32_stats_for_test(
    uint64_t *lu_att, uint64_t *lu_acc, uint64_t *lu_rej,
    uint64_t *chol_att, uint64_t *chol_acc, uint64_t *chol_rej,
    int reset) {
    zlu_counts.read(lu_att, lu_acc, lu_rej, reset);
    zchol_counts.read(chol_att, chol_acc, chol_rej, reset);
}
