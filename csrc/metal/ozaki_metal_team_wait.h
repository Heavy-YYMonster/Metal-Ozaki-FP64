#ifndef OZAKI_METAL_TEAM_WAIT_H
#define OZAKI_METAL_TEAM_WAIT_H

#include <atomic>
#include <cstdint>
#include <mach/mach_time.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>

#ifdef OZAKI_ENABLE_TEST_HOOKS
#include <chrono>
#include <limits>
#include <thread>
#endif

class OzakiMetalTeamSense {
public:
    OzakiMetalTeamSense() = default;
    OzakiMetalTeamSense(const OzakiMetalTeamSense &) = delete;
    OzakiMetalTeamSense &operator=(const OzakiMetalTeamSense &) = delete;

    ~OzakiMetalTeamSense() {
        pthread_cond_destroy(&changed_);
        pthread_mutex_destroy(&mutex_);
    }

    void reset() {
        state_.store(0, std::memory_order_relaxed);
    }

    void release(int next_sense) {
        const int previous = state_.exchange(next_sense, std::memory_order_release);
        if (previous & standby_bit) {
            // Serialize the notification with the waiter's final predicate check.
            pthread_mutex_lock(&mutex_);
            pthread_cond_broadcast(&changed_);
            pthread_mutex_unlock(&mutex_);
        }
    }

    void wait(int expected) {
#if defined(__aarch64__)
        for (int spin = 0; spin < 256; ++spin) {
            if (released(expected)) return;
            __asm__ __volatile__("yield" ::: "memory");
        }
        // Most panel barriers are separated by just a few microseconds.
        // Check the clock in batches, and stop spinning as soon as the sense changes.
        static const uint64_t spin_ticks = []() -> uint64_t {
            mach_timebase_info_data_t timebase{};
            if (mach_timebase_info(&timebase) != KERN_SUCCESS || timebase.numer == 0) return 0;
            return 50000ull * timebase.denom / timebase.numer;
        }();
        if (spin_ticks != 0) {
            const uint64_t start = mach_absolute_time();
            do {
                for (int spin = 0; spin < 32; ++spin) {
                    if (released(expected)) return;
                    __asm__ __volatile__("yield" ::: "memory");
                }
            } while (mach_absolute_time() - start < spin_ticks);
        }
#endif
        for (int retry = 0; retry < 4; ++retry) {
            if (released(expected)) return;
            sched_yield();
        }

        pthread_mutex_lock(&mutex_);
        // Register only for the generation still outstanding. A concurrent
        // release either observes standby or changes the sense before the CAS.
        int observed = state_.load(std::memory_order_acquire);
        while ((observed & sense_bit) != expected && !(observed & standby_bit)) {
            if (state_.compare_exchange_weak(observed, observed | standby_bit,
                                             std::memory_order_acquire)) break;
        }
        while (!released(expected)) {
            pthread_cond_wait(&changed_, &mutex_);
        }
        pthread_mutex_unlock(&mutex_);
    }

private:
    static constexpr int sense_bit = 1;
    static constexpr int standby_bit = 2;

    bool released(int expected) const {
        return (state_.load(std::memory_order_acquire) & sense_bit) == expected;
    }

    std::atomic<int> state_{0};
    pthread_mutex_t mutex_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t changed_ = PTHREAD_COND_INITIALIZER;
};

// Both fixed-width panel teams and dynamic backsolve teams use the same
// arrival protocol. Each supplies its own wait and notification strategy.
template<class Sense>
struct OzakiTeamBarrier {
    alignas(128) std::atomic<int> arrived{0};
    alignas(128) Sense sense;
    int count = 1;

    void init(int width) {
        arrived.store(0, std::memory_order_relaxed);
        sense.reset();
        count = width;
    }

    void wait(int &local_sense) { arrive(local_sense, count); }

    void wait_n(int &local_sense, int active) {
        if (active > 1) arrive(local_sense, active);
    }

private:
    void arrive(int &local_sense, int active) {
        local_sense ^= 1;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == active - 1) {
            arrived.store(0, std::memory_order_relaxed);
            sense.release(local_sense);
        } else {
            sense.wait(local_sense);
        }
    }
};

#ifdef OZAKI_ENABLE_TEST_HOOKS
template <typename Dispatch>
static int ozaki_mtl_test_team_width(int requested, Dispatch dispatch) {
    struct Visits {
        std::atomic<unsigned> mask{0};
        std::atomic<bool> invalid{false};
        std::atomic<int> width{0};
    } visits;
    constexpr int max_width = std::numeric_limits<unsigned>::digits - 1;
    const auto record = [](int tid, int width, void *opaque) {
        auto &state = *static_cast<Visits *>(opaque);
        if (tid < 0 || tid >= width || width > max_width) {
            state.invalid.store(true, std::memory_order_relaxed);
            return;
        }
        int observed = 0;
        if (!state.width.compare_exchange_strong(observed, width, std::memory_order_relaxed) &&
            observed != width) {
            state.invalid.store(true, std::memory_order_relaxed);
        }
        const unsigned bit = 1u << tid;
        if (state.mask.fetch_or(bit, std::memory_order_relaxed) & bit) {
            state.invalid.store(true, std::memory_order_relaxed);
        }
    };
    const int actual = dispatch(requested, record, &visits);
    if (actual < 1 || actual > max_width || actual != visits.width.load() || visits.invalid.load()) return -1;
    if (visits.mask.load() != ((1u << actual) - 1u)) return -1;
    return actual;
}

template <typename Barrier>
static double ozaki_mtl_test_barrier_wait_cpu_ms() {
    Barrier barrier;
    barrier.init(2);
    std::atomic<bool> arriving{false};
    int published[2] = {};
    bool checked[2] = {true, true};
    double cpu_ms = -1.0;
    const auto exchange = [&](int tid, int &sense) {
        for (int round = 1; round <= 256; ++round) {
            published[tid] = round;
            barrier.wait(sense);
            if (published[1 - tid] != round) checked[tid] = false;
            barrier.wait(sense);
        }
    };
    std::thread peer([&] {
        int sense = 0;
        timespec before{}, after{};
        const int start_rc = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
        arriving.store(true, std::memory_order_release);
        barrier.wait(sense);
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after) == 0 && start_rc == 0) {
            cpu_ms = (after.tv_sec - before.tv_sec) * 1e3 + (after.tv_nsec - before.tv_nsec) * 1e-6;
        }
        exchange(1, sense);
    });
    while (!arriving.load(std::memory_order_acquire)) sched_yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    int sense = 0;
    barrier.wait(sense);
    exchange(0, sense);
    peer.join();
    return checked[0] && checked[1] ? cpu_ms : -1.0;
}
#endif

#endif
