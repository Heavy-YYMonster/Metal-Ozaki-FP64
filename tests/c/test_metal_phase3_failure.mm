#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#import <objc/runtime.h>

#include "ozaki_metal.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>

using CommandBuffer = id<MTLCommandBuffer> (*)(id, SEL);

static CommandBuffer original_command_buffer;
static id<MTLCommandBuffer> first_buffer;
static id<MTLSharedEvent> release_first;
static bool first_was_pending;
static int requests;

/* Install only in this test process, after context creation and the reference
 * call. The first command runs on Metal. Allocation of the second fails. */
static id<MTLCommandBuffer> fail_second_buffer(id queue, SEL selector) {
    ++requests;
    if (requests == 2) {
        const auto status = first_buffer.status;
        first_was_pending = first_buffer && status >= MTLCommandBufferStatusCommitted &&
                            status < MTLCommandBufferStatusCompleted;
        id<MTLSharedEvent> event = release_first;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            event.signaledValue = 1;
        });
        return nil;
    }
    id<MTLCommandBuffer> cb = original_command_buffer(queue, selector);
    if (requests == 1) {
        first_buffer = cb;
        [cb encodeWaitForEvent:release_first value:1];
    }
    return cb;
}

static int fail(const char *why) {
    std::fprintf(stderr, "Phase 3 failure-recovery test: %s\n", why);
    return 1;
}

int main() {
    @autoreleasepool {
        char err[512] = {};
        std::unique_ptr<ozaki_metal_ctx_t, decltype(&ozaki_metal_destroy)> ctx(
            ozaki_metal_create(OZAKI_METAL_TILE_AUTO, err, sizeof(err)), &ozaki_metal_destroy);
        if (!ctx) return fail(err);
        constexpr int M = 11, N = 33, K = 65, S = 14;
        std::array<double, M * K> a;
        std::array<double, K * N> b;
        std::array<double, M * N> expected;
        std::array<double, M * N> got;
        for (int i = 0; i < M * K; ++i) a[i] = (i % 31 - 15) * 0x1p-5;
        for (int i = 0; i < K * N; ++i) b[i] = (i % 37 - 18) * 0x1p-5;

        if (ozaki_metal_dgemm(ctx.get(), M, N, K, a.data(), b.data(), expected.data(), S,
                             OZAKI_SCALE_FAST, OZAKI_CRT_LIMB16, OZAKI_METAL_PIPE_FULL_GPU,
                             32, nullptr, nullptr, nullptr) != 0) {
            return fail("serial reference did not complete");
        }
        const ozaki_metal_profile_options_t options = {
            OZAKI_METAL_DOUBLE_BUFFER, 5, OZAKI_METAL_CPU, OZAKI_METAL_GPU,
            32, OZAKI_METAL_TIMELINE_OFF
        };
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        release_first = [device newSharedEvent];
        if (!release_first) return fail("cannot create a test event to hold the first GPU buffer");
        Method method = class_getInstanceMethod([queue class], @selector(commandBuffer));
        if (!method) return fail("cannot locate Metal's commandBuffer method");
        original_command_buffer = reinterpret_cast<CommandBuffer>(method_getImplementation(method));
        const IMP original = method_setImplementation(method, reinterpret_cast<IMP>(fail_second_buffer));
        const int failed = ozaki_metal_dgemm_profile(
            ctx.get(), M, N, K, a.data(), b.data(), got.data(), S, OZAKI_SCALE_FAST,
            OZAKI_CRT_LIMB16, &options, nullptr, nullptr, nullptr);
        method_setImplementation(method, original);
        if (requests != 2 || failed == 0 || !first_was_pending ||
            first_buffer.status != MTLCommandBufferStatusCompleted) {
            return fail("the first committed buffer must be complete when submission fails");
        }
        first_buffer = nil;
        release_first = nil;

        if (ozaki_metal_dgemm_profile(
                ctx.get(), M, N, K, a.data(), b.data(), got.data(), S, OZAKI_SCALE_FAST,
                OZAKI_CRT_LIMB16, &options, nullptr, nullptr, nullptr) != 0 ||
            std::memcmp(got.data(), expected.data(), got.size() * sizeof(double)) != 0) {
            return fail("the reused context must reproduce the serial result bit for bit");
        }
        std::puts("Phase 3 failure recovery passed");
    }
    return 0;
}
