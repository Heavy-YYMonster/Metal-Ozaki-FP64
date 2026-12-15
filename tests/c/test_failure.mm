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
    std::fprintf(stderr, "Panel failure-recovery test: %s\n", why);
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

        ozaki_metal_gemm_options_t options;
        ozaki_metal_gemm_options_init(&options);
        options.s = S;
        options.backend = OZAKI_BACKEND_METAL;
        options.k_block_size = 32;
        auto multiply = [&](double *out) {
            return ozaki_metal_dgemm_blas(ctx.get(), OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                           M, N, K, 1, a.data(), K, b.data(), N, 0, out, N, &options, nullptr);
        };
        if (multiply(expected.data())) return fail("serial reference did not complete");
        options.schedule = OZAKI_METAL_DOUBLE_BUFFER;
        options.panel_rows = 5;
        options.scale_backend = OZAKI_METAL_CPU;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        release_first = [device newSharedEvent];
        if (!release_first) return fail("cannot create a test event to hold the first GPU buffer");
        Method method = class_getInstanceMethod([queue class], @selector(commandBuffer));
        if (!method) return fail("cannot locate Metal's commandBuffer method");
        original_command_buffer = reinterpret_cast<CommandBuffer>(method_getImplementation(method));
        const IMP original = method_setImplementation(method, reinterpret_cast<IMP>(fail_second_buffer));
        // Bound the failure case even if a future schedule waits on panel 1
        // before attempting panel 2. In that case first_was_pending is false.
        id<MTLSharedEvent> watchdog = release_first;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC),
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            if (!watchdog.signaledValue) watchdog.signaledValue = 1;
        });
        const int failed = multiply(got.data());
        method_setImplementation(method, original);
        if (requests != 2 || failed == 0 || !first_was_pending ||
            first_buffer.status != MTLCommandBufferStatusCompleted) {
            return fail("the first committed buffer must be complete when submission fails");
        }
        first_buffer = nil;
        release_first = nil;

        if (multiply(got.data()) != 0 ||
            std::memcmp(got.data(), expected.data(), got.size() * sizeof(double)) != 0) {
            return fail("the reused context must reproduce the serial result bit for bit");
        }
        std::puts("Panel failure recovery passed");
    }
    return 0;
}
