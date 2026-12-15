#ifndef OZAKI_METAL_GEMM_PROFILE_H
#define OZAKI_METAL_GEMM_PROFILE_H

#include "ozaki_metal_gemm_internal.h"

namespace __attribute__((visibility("hidden"))) ozaki {
namespace gemm {

struct SubmittedCommand {
    id<MTLCommandBuffer> cb;
    ozaki_metal_stage_t stage;
    uint64_t begin;
    uint64_t submit;
};

class ProfileRecorder {
public:
    ProfileRecorder(ozaki_metal_profile_t *profile, uint64_t start, int timeline)
        : profile_(profile), start_(start), events_(profile && timeline != OZAKI_METAL_TIMELINE_OFF) {
        if (profile_) {
            ozaki_metal_stage_event_t *buffer = profile_->events;
            const size_t capacity = profile_->event_capacity;
            *profile_ = {};
            profile_->events = buffer;
            profile_->event_capacity = capacity;
            profile_->actual_scale_backend = -1;
            profile_->actual_encode_backend = -1;
            profile_->actual_crt_backend = -1;
            profile_->actual_crt_mode = -1;
        }
    }

    uint64_t clock() const { return events_ ? ozaki_mtl_now_ns() : 0; }

    void host(ozaki_metal_stage_t stage, const PanelSlice &p, uint64_t begin) const {
        if (events_) event(stage, OZAKI_METAL_TIME_CPU_WALL, p, relative(begin), relative(ozaki_mtl_now_ns()));
    }

    bool tracks(ozaki_metal_stage_t stage) const {
        return events_ || (profile_ && is_gemm(stage));
    }

    void gpu(const SubmittedCommand &cmd, const PanelSlice &p, uint64_t observed) {
        if (!tracks(cmd.stage)) return;
        const double gpu_start = cmd.cb.GPUStartTime;
        const double gpu_end = cmd.cb.GPUEndTime;
        const bool has_gpu = gpu_start > 0.0 && gpu_end > gpu_start;
        const double gpu_ms = has_gpu ? (gpu_end - gpu_start) * 1000.0 : 0.0;
        if (is_gemm(cmd.stage)) {
            // Exactly one isolated GEMM CB per panel, retired in panel order.
            // Two slots allow only adjacent panels to overlap: panel i+2 is
            // submitted after i completes. Count shared GPU and wall time once.
            if (has_gpu) {
                const double overlap = std::max(0.0, std::min(gpu_end, previous_gemm_end_) -
                                                     std::max(gpu_start, previous_gemm_start_));
                gemm_gpu_ms_ += gpu_ms - overlap * 1000.0;
                previous_gemm_start_ = gpu_start;
                previous_gemm_end_ = gpu_end;
            }
            gemm_gpu_sum_ms_ += gpu_ms;
            const uint64_t wall_begin = cmd.begin;
            const uint64_t wall_end = (observed >= wall_begin) ? observed : wall_begin;
            if (!has_gemm_wall_) {
                gemm_wall_ms_ += (double)(wall_end - wall_begin) * 1e-6;
                gemm_wall_max_end_ = wall_end;
                has_gemm_wall_ = true;
            } else {
                const uint64_t clipped_begin = std::max(wall_begin, gemm_wall_max_end_);
                if (wall_end > clipped_begin) {
                    gemm_wall_ms_ += (double)(wall_end - clipped_begin) * 1e-6;
                }
                if (wall_end > gemm_wall_max_end_) {
                    gemm_wall_max_end_ = wall_end;
                }
            }
            gemm_all_gpu_ &= has_gpu;
        }
        const double start_ms = gpu_start * 1000.0 - (double)start_ * 1e-6;
        const double end_ms = gpu_end * 1000.0 - (double)start_ * 1e-6;
        const bool comparable = has_gpu && start_ms >= relative(cmd.submit) - 0.025 &&
                                end_ms <= relative(observed) + 0.025;
        ++gpu_commands_;
        all_gpu_ &= has_gpu;
        comparable_ &= comparable;
        if (events_) {
            const auto source = has_gpu ? OZAKI_METAL_TIME_GPU_COMMAND_BUFFER
                                        : OZAKI_METAL_TIME_COMMAND_BUFFER_WALL;
            event(cmd.stage, source, p, has_gpu ? start_ms : relative(cmd.submit),
                  has_gpu ? end_ms : relative(observed));
        }
    }

    void shape(const ozaki_metal_ctx_t *ctx, const GemmShape &g) {
        if (!profile_) return;
        profile_->stage_counters_available = ctx->stage_counters_available;
        profile_->effective_k_block = g.k_block;
        profile_->k_block_count = 1 + (g.k_pad - 1) / g.k_block;
        profile_->panel_rows = g.panel_rows;
        profile_->panel_count = g.panel_count;
        profile_->slot_count = g.slot_count;
        profile_->tile_m = g.tile_m;
        profile_->tile_n = g.tile_n;
        profile_->tile_simdgroups = g.tile_nsg;
        const uint64_t tiles = (uint64_t)(g.panel_count - 1) * (g.panel_rows_pad / g.tile_m) +
                               (uint64_t)(g.panel(g.panel_count - 1).rows_pad / g.tile_m);
        const uint64_t b_bytes = (uint64_t)g.batch * (uint64_t)g.n_pad * (uint64_t)g.k_pad;
        profile_->b_read_bytes_estimate = b_bytes > UINT64_MAX / tiles ? UINT64_MAX : b_bytes * tiles;
    }

    void finish(const ozaki_metal_ctx_t *ctx, uint64_t workspace) const {
        if (!profile_) return;
        profile_->workspace_bytes = workspace;
        profile_->workspace_reserved_bytes = reserved_workspace(ctx);
        profile_->gemm_gpu_ms = gemm_all_gpu_ ? gemm_gpu_ms_ : 0.0;
        profile_->gemm_gpu_sum_ms = gemm_all_gpu_ ? gemm_gpu_sum_ms_ : 0.0;
        profile_->gemm_wall_ms = gemm_wall_ms_;
        profile_->gpu_timestamps_available = gpu_commands_ != 0 && all_gpu_;
        profile_->gpu_timeline_comparable = gpu_commands_ != 0 && comparable_;
        profile_->native_total_ms = relative(ozaki_mtl_now_ns());
    }

private:
    static bool is_gemm(ozaki_metal_stage_t stage) {
        return stage == OZAKI_METAL_STAGE_GEMM_RAW || stage == OZAKI_METAL_STAGE_GEMM_MOD_U8 ||
               stage == OZAKI_METAL_STAGE_GEMM_MOD_I32;
    }

    double relative(uint64_t t) const { return (double)(t - start_) * 1e-6; }

    void event(ozaki_metal_stage_t stage, ozaki_metal_time_source_t source, const PanelSlice &p,
               double start, double end) const {
        const size_t i = profile_->event_count++;
        if (profile_->events && i < profile_->event_capacity) {
            profile_->events[i] = {stage, source, p.index, p.slot, p.row_begin, p.rows, p.rows_pad,
                                   start, end};
        }
    }

    ozaki_metal_profile_t *profile_;
    uint64_t start_;
    bool events_;
    size_t gpu_commands_ = 0;
    bool all_gpu_ = true;
    bool comparable_ = true;
    bool gemm_all_gpu_ = true;
    double gemm_gpu_ms_ = 0.0;
    double gemm_gpu_sum_ms_ = 0.0;
    double previous_gemm_start_ = 0.0, previous_gemm_end_ = 0.0;
    bool has_gemm_wall_ = false;
    uint64_t gemm_wall_max_end_ = 0;
    double gemm_wall_ms_ = 0.0;
};

/* A slot is reused only after its result has been consumed. With stage
 * profiling we retire each command immediately, with fused dispatch two
 * successive panels can be in flight. Always drain before releasing views. */
class PanelCommands {
public:
    PanelCommands(const ozaki_metal_ctx_t *ctx, ProfileRecorder &rec)
        : queue_(ctx->queue), rec_(rec) {}

    ~PanelCommands() {
        for (auto &cmd : pending_) [cmd.cb waitUntilCompleted];
    }

    template <typename Encode>
    bool submit(const PanelSlice &p, ozaki_metal_stage_t stage, Encode encode) {
        auto &cmd = pending_[p.slot];
        if (cmd.cb) return false;
        const bool timed = rec_.tracks(stage);
        const uint64_t begin = timed ? ozaki_mtl_now_ns() : 0;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        if (!cb || !encode(cb)) return false;
        for (const auto &pending : pending_) {
            if (pending.cb.status == MTLCommandBufferStatusError) return false;
        }
        cmd = {cb, stage, begin, timed ? ozaki_mtl_now_ns() : 0};
        [cb commit];
        rec_.host(OZAKI_METAL_STAGE_SUBMIT, p, begin);
        return true;
    }

    bool retire(const PanelSlice &p) {
        auto &cmd = pending_[p.slot];
        const uint64_t wait_start = rec_.clock();
        [cmd.cb waitUntilCompleted];
        const bool ok = cmd.cb.status == MTLCommandBufferStatusCompleted;
        if (ok && rec_.tracks(cmd.stage)) rec_.gpu(cmd, p, ozaki_mtl_now_ns());
        rec_.host(OZAKI_METAL_STAGE_WAIT, p, wait_start);
        cmd.cb = nil;
        return ok;
    }

private:
    SubmittedCommand pending_[2] = {};
    id<MTLCommandQueue> queue_;
    ProfileRecorder &rec_;
};

} // namespace gemm
} // namespace ozaki

#endif
