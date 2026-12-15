#ifndef OZAKI_METAL_COMMON_H
#define OZAKI_METAL_COMMON_H

#import <Metal/Metal.h>

#include "ozaki.h"
#include "ozaki_metal_shared.h"
#include "../ozaki_cpu_threads.h"

#include <algorithm>
#include <cfenv>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <time.h>
#include <type_traits>
#include <unistd.h>
#include <utility>

#ifndef OZAKI_DEFAULT_SHADER_DIR
#define OZAKI_DEFAULT_SHADER_DIR "csrc/metal/shaders"
#endif

inline uint64_t ozaki_mtl_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

inline double ozaki_mtl_ns_to_ms(uint64_t ns) {
    return static_cast<double>(ns) * 1e-6;
}

/* Leave headroom for system graphics. An unavailable recommendation preserves the existing cap. */
inline uint64_t ozaki_mtl_profile_working_set_limit(
    uint64_t recommended, ozaki_resource_profile_t profile, uint64_t existing_limit) {
    if (!recommended || profile == OZAKI_RESOURCE_PROFILE_PERFORMANCE) return existing_limit;
    const uint64_t profile_limit = profile == OZAKI_RESOURCE_PROFILE_BALANCED
        ? recommended / 2 : (recommended / 10) * 3 + (recommended % 10) * 3 / 10;
    return std::min(existing_limit, profile_limit);
}

inline uint64_t ozaki_mtl_profile_idle_plane_limit(ozaki_resource_profile_t profile) {
    if (profile == OZAKI_RESOURCE_PROFILE_BALANCED) return uint64_t{1} << 30;
    if (profile == OZAKI_RESOURCE_PROFILE_BACKGROUND) return uint64_t{256} << 20;
    return UINT64_MAX;
}

inline int ozaki_mtl_round_up_i(int v, int align) {
    if (v <= 0 || align <= 0) return 0;
    const int64_t padded = (((int64_t)v + align - 1) / align) * align;
    return padded <= INT_MAX ? (int)padded : 0;
}

inline id<MTLBuffer> ozaki_mtl_ensure_shared_buf(id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t bytes) {
    const size_t req = std::max(bytes, size_t{256});
    if (!dev || req > dev.maxBufferLength) return nil;
    if (!slot || slot.length < req) {
        slot = nil;
        id<MTLBuffer> resized = [dev newBufferWithLength:req options:MTLResourceStorageModeShared];
        if (!resized) return nil;
        slot = resized;
    }
    return slot;
}

inline size_t ozaki_mtl_host_page_size(void) {
    static const size_t page_size = []() {
        long ps = sysconf(_SC_PAGESIZE);
        return (ps > 0) ? (size_t)ps : size_t{16384};
    }();
    return page_size;
}

static inline __attribute__((ns_returns_retained)) id<MTLBuffer>
ozaki_mtl_make_mapped_host_plane(id<MTLDevice> dev, size_t bytes) {
    const size_t page_size = ozaki_mtl_host_page_size();
    if (!dev || bytes < page_size || bytes % page_size != 0 || bytes > dev.maxBufferLength) return nil;
    void *memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) return nil;

    // The Metal buffer's deallocator holds the mapping until the final reference is released.
    const std::shared_ptr<void> backing(memory, [bytes](void *address) { (void)munmap(address, bytes); });
    return [dev newBufferWithBytesNoCopy:memory
                                  length:bytes
                                 options:MTLResourceStorageModeShared
                             deallocator:^(void *, NSUInteger) { (void)backing.get(); }];
}

inline __attribute__((ns_returns_retained)) id<MTLBuffer>
ozaki_mtl_wrap_nocopy_buffer(id<MTLDevice> dev, const void *ptr, size_t bytes) {
    const size_t page_size = ozaki_mtl_host_page_size();
    if (!dev || !ptr || bytes < page_size || bytes > dev.maxBufferLength) return nil;
    if (((uintptr_t)ptr % page_size) != 0 || (bytes % page_size) != 0) return nil;
    return [dev newBufferWithBytesNoCopy:(void *)ptr
                                  length:bytes
                                 options:MTLResourceStorageModeShared
                             deallocator:nil];
}

inline bool ozaki_mtl_ranges_overlap(const void *p1, size_t len1, const void *p2, size_t len2) {
    if (!p1 || !p2 || len1 == 0 || len2 == 0) return false;
    const uintptr_t a0 = (uintptr_t)p1;
    const uintptr_t b0 = (uintptr_t)p2;
    const uintptr_t a1 = (a0 <= UINTPTR_MAX - len1) ? (a0 + len1) : UINTPTR_MAX;
    const uintptr_t b1 = (b0 <= UINTPTR_MAX - len2) ? (b0 + len2) : UINTPTR_MAX;
    return a0 < b1 && b0 < a1;
}

inline bool ozaki_mtl_checked_size(size_t limit, size_t elem_bytes, std::initializer_list<int> dims, size_t &size) {
    size = elem_bytes;
    if (size > limit) return false;
    for (int dim : dims) {
        if (dim <= 0 || size > limit / (size_t)dim) return false;
        size *= (size_t)dim;
    }
    return true;
}

inline bool ozaki_mtl_alloc_shared(
    id<MTLDevice> dev, id<MTLBuffer> __strong &slot, size_t elem_bytes,
    std::initializer_list<int> dims, uint64_t &requested) {
    size_t size;
    if (!dev || !ozaki_mtl_checked_size(dev.maxBufferLength, elem_bytes, dims, size) ||
        !ozaki_mtl_ensure_shared_buf(dev, slot, size)) return false;
    requested += std::max(size, size_t{256});
    return true;
}

// Takes ownership of file, including on read failure.
inline bool ozaki_mtl_read_file_str(FILE *file, std::string &out, size_t limit = SIZE_MAX) {
    if (!file) return false;
    const std::unique_ptr<FILE, decltype(&std::fclose)> owned(file, std::fclose);
    const long size = std::fseek(file, 0, SEEK_END) == 0 ? std::ftell(file) : -1;
    if (size < 0 || static_cast<size_t>(size) > limit ||
        std::fseek(file, 0, SEEK_SET) != 0) return false;
    out.resize(static_cast<size_t>(size));
    return std::fread(out.data(), 1, out.size(), file) == out.size();
}

inline bool ozaki_mtl_read_file_str(const std::string &path, std::string &out) {
    return ozaki_mtl_read_file_str(std::fopen(path.c_str(), "rb"), out);
}

inline std::string ozaki_mtl_canonicalize_dir_path(const char *dir) {
    if (!dir || dir[0] == '\0') return {};
    char resolved[PATH_MAX];
    if (realpath(dir, resolved) != nullptr) {
        return std::string(resolved);
    }
    return std::string(dir);
}

/* The context's resolved shader directory takes precedence for late-loaded shaders.
 * When source is requested, fall through to the next candidate on a read failure. */
inline std::string ozaki_mtl_find_shader_dir(
    const char *filename, const char *runtime_dir = nullptr, std::string *source = nullptr) {
    const char *candidates[] = {
        runtime_dir,
        std::getenv("OZAKI_SHADER_DIR"),
        OZAKI_DEFAULT_SHADER_DIR,
        "../csrc/metal/shaders",
        "../../csrc/metal/shaders"
    };
    for (const char *dir : candidates) {
        if (!dir || dir[0] == '\0') continue;
        const std::string path = std::string(dir) + "/" + filename;
        if (source) {
            if (ozaki_mtl_read_file_str(path, *source)) return dir;
        } else if (FILE *file = std::fopen(path.c_str(), "rb")) {
            std::fclose(file);
            return dir;
        }
    }
    return {};
}

inline void ozaki_mtl_fill_crt_params(const ozaki_moduli_table_t *tbl, int M, int N, ozaki_mtl_crt_params_t *out) {
    memset(out, 0, sizeof(*out));
    const int m_nlimbs = std::clamp(tbl->M_nlimbs, 0, OZAKI_MTL_MAX_LIMBS);
    const int m_half_nlimbs = std::clamp(tbl->M_half_nlimbs, 0, m_nlimbs);
    out->s = tbl->s;
    out->M = M;
    out->N = N;
    out->M_nlimbs = m_nlimbs;
    out->M_half_nlimbs = m_half_nlimbs;
    for (int t = 0; t < tbl->s; t++) {
        out->m[t] = (uint32_t)tbl->m[t];
        out->q_weight_f32[t] = tbl->q_weight_f32[t];
        // Fixed-width reconstruction reads zero-extended weights.
        const int limbs = std::clamp(tbl->Mi_yi_nlimbs[t], 0, m_nlimbs);
        out->Mi_yi_nlimbs[t] = limbs;
        std::copy_n(tbl->Mi_yi_limbs[t], limbs, out->Mi_yi_limbs[t]);
    }
    std::copy_n(tbl->M_limbs, m_nlimbs, out->M_limbs);
    std::copy_n(tbl->M_half_limbs, m_half_nlimbs, out->M_half_limbs);
}

inline void ozaki_mtl_fill_crt_epilogue(
    const ozaki_alpha_decomp_t &alpha_dec, double beta,
    uint32_t c_row_stride, uint32_t c_col_stride, ozaki_mtl_crt_epilogue_t &ep) {
    ep = {};
    ep.alpha_kind = alpha_dec.kind;
    ep.alpha_sign = alpha_dec.sign;
    ep.alpha_exp2 = alpha_dec.exp2_shift;
    ep.alpha_nlimbs = alpha_dec.mant_nlimbs;
    for (int i = 0; i < 4; ++i) ep.alpha_limbs[i] = alpha_dec.mant_limbs[i];
    ep.beta_kind = (beta == 0.0) ? 0 : ((beta == 1.0) ? 1 : ((beta == -1.0) ? 2 : 3));
    ep.pad0 = 0;
    const ozaki_u32pair_t beta_u2 = ozaki_f64_to_u32pair(beta);
    ep.beta_lo = beta_u2.lo;
    ep.beta_hi = beta_u2.hi;
    ep.c_row_stride = c_row_stride;
    ep.c_col_stride = c_col_stride;
}

class OzakiPthreadAttributes {
public:
    explicit OzakiPthreadAttributes(size_t stack_size, qos_class_t qos = QOS_CLASS_UNSPECIFIED)
        : initialized_(pthread_attr_init(&attr_) == 0),
          valid_(initialized_ && pthread_attr_setstacksize(&attr_, stack_size) == 0 &&
                 (qos == QOS_CLASS_UNSPECIFIED || pthread_attr_set_qos_class_np(&attr_, qos, 0) == 0)) {}
    OzakiPthreadAttributes(const OzakiPthreadAttributes &) = delete;
    OzakiPthreadAttributes &operator=(const OzakiPthreadAttributes &) = delete;
    ~OzakiPthreadAttributes() {
        if (initialized_) pthread_attr_destroy(&attr_);
    }

    const pthread_attr_t *get() const { return valid_ ? &attr_ : nullptr; }

private:
    pthread_attr_t attr_;
    bool initialized_;
    bool valid_;
};

/* Reuse one 8 MiB thread for solver lookahead on a Metal context. */
class OzakiAsyncWorker {
public:
    using Task = void *(*)(void *);

    explicit OzakiAsyncWorker(ozaki_resource_profile_t profile) : profile_(profile) {}
    OzakiAsyncWorker(const OzakiAsyncWorker &) = delete;
    OzakiAsyncWorker &operator=(const OzakiAsyncWorker &) = delete;

    ~OzakiAsyncWorker() {
        if (!thread_) return;
        wait();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        pthread_join(thread_, nullptr);
    }

    bool submit(Task task, void *arg) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Reserve the slot through the submitter's join, even if work already finished.
        if (occupied_) return false;
        if (!thread_) {
            const auto qos = profile_ == OZAKI_RESOURCE_PROFILE_BACKGROUND ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED;
            OzakiPthreadAttributes attr(8u * 1024u * 1024u, qos);
            pthread_t thread = nullptr;
            if (!attr.get() || pthread_create(&thread, attr.get(), run, this) != 0) return false;
            thread_ = thread;
        }
        task_ = task;
        arg_ = arg;
        have_environment_ = std::fegetenv(&environment_) == 0;
        occupied_ = true;
        changed_.notify_one();
        return true;
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return task_ == nullptr; });
        occupied_ = false;
    }

private:
    friend struct OzakiAsyncWorkerTestAccess;

    static void *run(void *opaque) {
        auto &self = *static_cast<OzakiAsyncWorker *>(opaque);
        ozaki_cpu_task_profile = self.profile_;
        std::unique_lock<std::mutex> lock(self.mutex_);
        while (true) {
            self.changed_.wait(lock, [&] { return self.task_ || self.stopping_; });
            if (self.stopping_) return nullptr;
            const Task task = self.task_;
            void *arg = self.arg_;
            // Transient pthreads inherit the caller's floating-point environment.
            if (self.have_environment_) (void)std::fesetenv(&self.environment_);
            lock.unlock();
            task(arg);
            lock.lock();
            self.task_ = nullptr;
            self.arg_ = nullptr;
            self.changed_.notify_one();
        }
    }

    const ozaki_resource_profile_t profile_;
    std::mutex mutex_;
    std::condition_variable changed_;
    pthread_t thread_ = nullptr;
    Task task_ = nullptr;
    void *arg_ = nullptr;
    std::fenv_t environment_{};
    bool have_environment_ = false;
    bool occupied_ = false;
    bool stopping_ = false;
};

/* Declare after objects captured by the worker so they outlive the join. */
class OzakiAsyncJoin {
public:
    explicit OzakiAsyncJoin(OzakiAsyncWorker *worker) : worker_(worker) {}
    OzakiAsyncJoin(const OzakiAsyncJoin &) = delete;
    OzakiAsyncJoin &operator=(const OzakiAsyncJoin &) = delete;
    ~OzakiAsyncJoin() { wait(); }

    template <typename Fn>
    bool launch(Fn &&fn) {
        wait();
        if (!worker_) return false;
        using Work = std::decay_t<Fn>;
        Work *work = new (std::nothrow) Work(std::forward<Fn>(fn));
        if (!work) return false;
        const auto entry = [](void *arg) -> void * {
            @autoreleasepool {
                auto *task = static_cast<Work *>(arg);
                (*task)();
                delete task;
            }
            return nullptr;
        };
        worker_job_ = worker_->submit(entry, work);
        if (!worker_job_) delete work;
        return worker_job_;
    }

    void wait() {
        if (worker_job_) {
            worker_->wait();
            worker_job_ = false;
        }
    }

private:
    OzakiAsyncWorker *worker_;
    bool worker_job_ = false;
};

#endif
