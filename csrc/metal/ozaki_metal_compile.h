#ifndef OZAKI_METAL_COMPILE_H
#define OZAKI_METAL_COMPILE_H

#import <Metal/Metal.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

class __attribute__((visibility("hidden"))) OzakiMetalCompileLease {
public:
    OzakiMetalCompileLease();
    ~OzakiMetalCompileLease();
    OzakiMetalCompileLease(OzakiMetalCompileLease &&other) noexcept;
    OzakiMetalCompileLease(const OzakiMetalCompileLease &) = delete;
    OzakiMetalCompileLease &operator=(const OzakiMetalCompileLease &) = delete;

private:
    bool active_ = true;
};

struct OzakiMxpVariants;
struct OzakiZmxpVariants;
struct OzakiFastmmVariants;

template <class T>
struct OzakiMetalVariantSlot {
    std::mutex mutex;
    std::shared_ptr<T> state;
};

struct OzakiMetalVariants {
    OzakiMetalVariantSlot<OzakiMxpVariants> mxp;
    OzakiMetalVariantSlot<OzakiZmxpVariants> zmxp;
    OzakiMetalVariantSlot<OzakiFastmmVariants> fastmm;
};

namespace ozaki_mtl {

enum class ProbeStatus { Unchecked, Unsupported, Ready };

__attribute__((visibility("hidden")))
bool load_source(const std::string &dir, const char *file, std::string &out,
                 std::string *error = nullptr);
__attribute__((visibility("hidden")))
bool find_source(const char *file, const char *runtime_dir, std::string &out,
                 std::string *error = nullptr);
__attribute__((visibility("hidden")))
id<MTLLibrary> compile(id<MTLDevice> dev, const std::string &source,
                       NSDictionary<NSString *, NSObject *> *macros = nil,
                       std::string *error = nullptr, MTLLanguageVersion version = MTLLanguageVersion4_0,
                       ProbeStatus *failure = nullptr);
__attribute__((visibility("hidden")))
id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                    const char *name, std::string *error = nullptr,
                                    ProbeStatus *failure = nullptr);

template <class Pipes>
struct PipelineEntry {
    id<MTLComputePipelineState> __strong Pipes::*field;
    const char *name;
};

enum class MxpMode { Base, BF16, FP8 };

struct __attribute__((visibility("hidden"))) MxpProgram {
    id<MTLDevice> dev;
    const std::string &source;
    NSDictionary<NSString *, NSObject *> *macros;
    MxpMode mode;
    const char *debug_env;

    template<class Pipes, size_t N, class Configure, class Probe>
    static ProbeStatus prepare(Pipes &pending, const PipelineEntry<Pipes> (&entries)[N],
                               Configure configure, Probe probe) {
        @try {
            const auto built = configure().load(pending, entries);
            return built == ProbeStatus::Ready ? probe(pending) : built;
        } @catch (NSException *) {
            // Configuration and probe submission failures can be transient.
            return ProbeStatus::Unchecked;
        }
    }

private:
    template <class Pipes, size_t N>
    ProbeStatus load(Pipes &out, const PipelineEntry<Pipes> (&entries)[N]) const {
        @try {
            ProbeStatus failure = ProbeStatus::Unchecked;
            auto lib = library(failure);
            if (!lib) return failure;
            for (const auto &entry : entries) {
                auto pso = make_pso(lib, entry.name, failure);
                if (!pso) return failure;
                out.*entry.field = pso;
            }
            return ProbeStatus::Ready;
        } @catch (NSException *ex) {
            return exception_status(ex);
        }
    }

    id<MTLLibrary> library(ProbeStatus &failure) const;
    id<MTLComputePipelineState> make_pso(id<MTLLibrary> lib, const char *name, ProbeStatus &failure) const;
    ProbeStatus exception_status(NSException *ex) const;
};

// Per context, tile and precision. Publish only a complete, numerically verified set.
class __attribute__((visibility("hidden"))) MxpCapability {
    std::mutex mutex;
    std::atomic<ProbeStatus> status{ProbeStatus::Unchecked};

public:
    template <class Pipes, size_t N, class Configure, class Probe>
    bool ensure(Pipes &out, const PipelineEntry<Pipes> (&entries)[N], Configure configure, Probe probe) {
        auto result = status.load(std::memory_order_acquire);
        if (result != ProbeStatus::Unchecked) return result == ProbeStatus::Ready;
        std::lock_guard<std::mutex> lock(mutex);
        result = status.load(std::memory_order_relaxed);
        if (result != ProbeStatus::Unchecked) return result == ProbeStatus::Ready;
        @autoreleasepool {
            Pipes pending{};
            result = MxpProgram::prepare(pending, entries, configure, probe);
            if (result == ProbeStatus::Ready) {
                for (const auto &entry : entries) out.*entry.field = pending.*entry.field;
            }
            status.store(result, std::memory_order_release);
            return result == ProbeStatus::Ready;
        }
    }
};

#if defined(OZAKI_ENABLE_TEST_HOOKS)
struct CacheStats {
    size_t libraries;
    size_t pipelines;
    size_t library_hits;
    size_t pipeline_hits;
};

__attribute__((visibility("hidden"))) CacheStats cache_stats();
#endif

} // namespace ozaki_mtl

#endif
