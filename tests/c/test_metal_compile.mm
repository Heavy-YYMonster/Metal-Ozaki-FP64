#include "ozaki_metal_gemm_internal.h"
#include "ozaki_metal_compile.h"
#include "ozaki_metal_fastmm_plan.h"

#include <condition_variable>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "test_metal_compile:%d: %s\n", __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

using namespace ozaki_mtl;

// A Metal implementation may fail without a UTF-8 diagnostic.
@interface FailingCompiler : NSObject
@property(nonatomic, strong) NSError *libraryFailure;
@property(nonatomic, strong) NSError *pipelineFailure;
@property(nonatomic, copy) NSExceptionName pipelineException;
@property(nonatomic) BOOL missingFunction;
@property(nonatomic) MTLLanguageVersion version;
@end
@implementation FailingCompiler
- (id<MTLDevice>)device { return (id<MTLDevice>)self; }
- (NSString *)localizedDescription { return nil; }
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options
                                 error:(NSError **)error {
    _version = options.languageVersion;
    *error = _libraryFailure;
    return _libraryFailure ? nil : (id<MTLLibrary>)self;
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name {
    return _missingFunction && [name isEqualToString:@"entry"] ? nil : (id<MTLFunction>)self;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)fn
                                                             error:(NSError **)error {
    if (_pipelineException) [NSException raise:_pipelineException format:@"test PSO failure"];
    *error = _pipelineFailure;
    return _pipelineFailure ? nil : (id<MTLComputePipelineState>)self;
}
@end

static void test_missing_diagnostics() {
    FailingCompiler *compiler = [FailingCompiler new];
    compiler.libraryFailure = compiler.pipelineFailure = (NSError *)[FailingCompiler new];
    std::string error;
    CHECK(!compile(compiler.device, "shader", nil, &error));
    CHECK(error == "Metal library compile failed");
    CHECK(!pipeline(compiler.device, (id<MTLLibrary>)compiler, "entry", &error));
    CHECK(error == "PSO failed");
}

template <class Work>
static void run_concurrently(Work work) {
    std::mutex mutex;
    std::condition_variable start;
    int ready = 0;
    auto worker = [&](int index) {
        @autoreleasepool {
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (++ready == 2) start.notify_all();
                start.wait(lock, [&] { return ready == 2; });
            }
            work(index);
        }
    };
    std::thread first(worker, 0), second(worker, 1);
    first.join();
    second.join();
}

static void test_capabilities(MxpMode mode) {
    struct Pipes { id<MTLComputePipelineState> pack = nil, gemm = nil; };
    const PipelineEntry<Pipes> entries[] = {{&Pipes::pack, "pack"}, {&Pipes::gemm, "entry"}};
    const std::string source = "shader";
    MTLLanguageVersion expected = MTLLanguageVersion4_0;
    if (mode == MxpMode::FP8) {
        expected = static_cast<MTLLanguageVersion>(0); // No compile on an older SDK or OS.
#if defined(__MAC_27_0)
        if (@available(macOS 27.0, *)) expected = MTLLanguageVersion4_1;
#endif
    }
    enum class Fault { None, Configure, Submit };
    auto check = [&](NSError *library, NSError *pso, bool missing, ProbeStatus probe, bool retry,
                     NSExceptionName exception = nil, Fault fault = Fault::None) {
        OzakiMetalCompileLease lease;
        FailingCompiler *compiler = [FailingCompiler new];
        compiler.libraryFailure = library;
        compiler.pipelineFailure = pso;
        compiler.pipelineException = exception;
        compiler.missingFunction = missing;
        MxpCapability capability;
        Pipes out;
        int attempts = 0;
        auto ensure = [&] {
            return capability.ensure(out, entries, [&] {
                ++attempts;
                if (fault == Fault::Configure) [NSException raise:NSMallocException format:@"configuration"];
                return MxpProgram{compiler.device, source, nil, mode, "OZAKI_MXP_DEBUG"};
            }, [&](const Pipes &pending) {
                CHECK(pending.pack && pending.gemm && !out.pack && !out.gemm);
                if (fault == Fault::Submit) [NSException raise:NSInternalInconsistencyException format:@"probe"];
                return probe;
            });
        };
        CHECK(!ensure() && !out.pack && !out.gemm);
        if (fault != Fault::Configure) CHECK(compiler.version == expected);
        fault = Fault::None;
        compiler.libraryFailure = compiler.pipelineFailure = nil;
        compiler.pipelineException = nil;
        compiler.missingFunction = NO;
        probe = ProbeStatus::Ready;
        const bool recover = retry && expected != 0;
        run_concurrently([&](int) { CHECK(ensure() == recover); });
        CHECK(attempts == (recover ? 2 : 1) && (out.pack != nil) == recover && (out.gemm != nil) == recover);
    };
    auto error = [](NSInteger code) { return [NSError errorWithDomain:MTLLibraryErrorDomain code:code userInfo:nil]; };
    check(error(MTLLibraryErrorCompileFailure), nil, false, ProbeStatus::Ready, false);
    check(nil, error(MTLLibraryErrorUnsupported), false, ProbeStatus::Ready, false);
#if defined(__MAC_26_4)
    if (@available(macOS 26.4, *))
        check(nil, [NSError errorWithDomain:MTLDeviceErrorDomain code:MTLDeviceErrorNotSupported userInfo:nil],
              false, ProbeStatus::Ready, false);
#endif
    check(nil, nil, false, ProbeStatus::Ready, false, NSInvalidArgumentException);
    check(nil, nil, false, ProbeStatus::Ready, true, NSMallocException);
    if (expected) check(nil, nil, false, ProbeStatus::Ready, true, nil, Fault::Configure);
    check(nil, nil, false, ProbeStatus::Ready, true, nil, Fault::Submit);
    check(nil, nil, true, ProbeStatus::Ready, false);
    check(nil, nil, false, ProbeStatus::Unsupported, false);
    check(error(MTLLibraryErrorInternal), nil, false, ProbeStatus::Ready, true);
    check(nil, [NSError errorWithDomain:NSPOSIXErrorDomain code:ENOMEM userInfo:nil], false, ProbeStatus::Ready, true);
    check(nil, nil, false, ProbeStatus::Unchecked, true);
}

static void write_file(const std::string &path, const char *contents) {
    std::ofstream file(path);
    file << contents;
    file.close();
    CHECK(file.good());
}

static std::string scratch_dir() {
    std::string dir = [NSTemporaryDirectory() fileSystemRepresentation];
    dir += "ozaki-test-compile-XXXXXX";
    CHECK(mkdtemp(dir.data()));
    return dir;
}

static std::string expand(const std::string &dir, const char *file) {
    std::string source, error;
    const bool loaded = load_source(dir, file, source, &error);
    if (!loaded) std::fprintf(stderr, "%s\n", error.c_str());
    CHECK(loaded);
    return source;
}

static void test_source_expansion() {
    const std::string root = scratch_dir();
    const std::string dir = root + "/shaders";
    const std::string fallback = root + "/fallback";
    CHECK(std::filesystem::create_directory(dir));
    CHECK(std::filesystem::create_directory(fallback));
    const std::string shader = dir + "/loader.metal";
    const std::string middle = dir + "/ozaki_middle.metal.h";
    const std::string leaf = dir + "/ozaki_leaf.metal.h";
    write_file(root + "/ozaki_metal_shared.h", "#define REAL_HEADER 1\n");
    write_file(root + "/ozaki_metal_zgemm_shared.h", "#define COMPLEX_HEADER 2\n");
    write_file(shader, "#include <metal_stdlib>\n"
        "/*\n#include \"ignore_me.h\"\n*/\n"
        "#include \"ozaki_metal_shared.h\"\n"
        "#include \"ozaki_metal_zgemm_shared.h\"\n"
        "#if FROM_SHADER\n # include \"ozaki_middle.metal.h\"\n#endif\n");
    write_file(middle, "#ifndef MIDDLE\n#define MIDDLE\n#include \"ozaki_leaf.metal.h\"\n#endif\n");
    write_file(leaf, "#define LEAF 42");
    const auto first = expand(dir, "loader.metal");
    CHECK(first.find("#include <metal_stdlib>") != std::string::npos);
    CHECK(first.find("/*\n#include \"ignore_me.h\"\n*/") != std::string::npos);
    CHECK(first.find("#define REAL_HEADER 1") != std::string::npos);
    CHECK(first.find("#define COMPLEX_HEADER 2") != std::string::npos);
    CHECK(first.find("#if FROM_SHADER\n#ifndef MIDDLE") != std::string::npos);
    CHECK(first.find("#define LEAF 42\n#endif") != std::string::npos);

    auto expect_failure = [&](const char *diagnostic) {
        std::string source = first, error;
        CHECK(!load_source(dir, "loader.metal", source, &error));
        CHECK(error.find(diagnostic) != std::string::npos && source == first);
    };
    write_file(leaf, "#include \"ozaki_middle.metal.h\"\n");
    expect_failure("cycle");
    for (const char *bad : {"../ozaki_leaf.metal.h", "/ozaki_leaf.metal.h",
                            "other/ozaki_leaf.metal.h", "ozaki_..metal.h", "arbitrary.h"}) {
        const std::string directive = std::string("#include \"") + bad + "\"\n";
        write_file(leaf, directive.c_str());
        expect_failure("Unsupported Metal include");
    }
    CHECK(std::filesystem::remove(leaf));
    expect_failure("Cannot read Metal include");
    const std::string outside = root + "/outside.metal.h";
    write_file(outside, "#define LEAF 99\n");
    std::filesystem::create_symlink(outside, leaf);
    expect_failure("Cannot read Metal include");
    CHECK(std::filesystem::remove(leaf));

    write_file(fallback + "/loader.metal", "#define FALLBACK 1\n");
    const char *configured = std::getenv("OZAKI_SHADER_DIR");
    const bool restore = configured != nullptr;
    const std::string saved = configured ? configured : "";
    CHECK(setenv("OZAKI_SHADER_DIR", fallback.c_str(), 1) == 0);
    std::string source, error;
    CHECK(!find_source("loader.metal", dir.c_str(), source, &error));
    CHECK(error.find("ozaki_leaf.metal.h") != std::string::npos);
    write_file(leaf, "#define LEAF 42");
    CHECK(find_source("loader.metal", dir.c_str(), source) && source == first);
    CHECK(std::filesystem::remove(shader));
    CHECK(find_source("loader.metal", dir.c_str(), source) && source == "#define FALLBACK 1\n");
    CHECK((restore ? setenv("OZAKI_SHADER_DIR", saved.c_str(), 1) : unsetenv("OZAKI_SHADER_DIR")) == 0);
    std::filesystem::remove_all(root);
}

static id<MTLLibrary> compile_checked(id<MTLDevice> dev, const std::string &src,
                                     NSDictionary<NSString *, NSObject *> *macros) {
    std::string error;
    id<MTLLibrary> library = compile(dev, src, macros, &error);
    if (!library) std::fprintf(stderr, "Metal compile error: %s\n", error.c_str());
    CHECK(library);
    return library;
}

static unsigned run_shader(id<MTLDevice> dev, id<MTLComputePipelineState> pso) {
    CHECK(pso);
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLBuffer> output = [dev newBufferWithLength:sizeof(unsigned)
                                           options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    CHECK(output && encoder);
    [encoder setComputePipelineState:pso];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    CHECK(command.status == MTLCommandBufferStatusCompleted);
    return *static_cast<const unsigned *>(output.contents);
}

static void test_compile_cache(id<MTLDevice> dev) {
    OzakiMetalCompileLease lease;
    const std::string root = scratch_dir();
    const std::string dir = root + "/shaders";
    CHECK(std::filesystem::create_directory(dir));
    const std::string header = root + "/ozaki_metal_shared.h";
    const std::string leaf = dir + "/ozaki_leaf.metal.h";
    constexpr char shader[] = R"(
#include <metal_stdlib>
#include "ozaki_metal_shared.h"
using namespace metal;

kernel void ENTRY(device uint *out [[buffer(0)]]) {
    out[0] = BASE + VALUE + OFFSET;
}
)";
    write_file(dir + "/a.metal", shader);
    write_file(dir + "/b.metal", shader);
    write_file(header, "#include \"ozaki_middle.metal.h\"\n");
    write_file(dir + "/ozaki_middle.metal.h", "#include \"ozaki_leaf.metal.h\"\n");
    write_file(leaf, "#define ENTRY write_value\n#define BASE 10\n");
    const std::string first = expand(dir, "a.metal"), second = expand(dir, "b.metal");
    NSDictionary<NSString *, NSObject *> *macros = @{@"VALUE": @17, @"OFFSET": @2};
    id<MTLLibrary> library[2] = {};
    id<MTLComputePipelineState> pso[2] = {};
    const auto cold = cache_stats();
    run_concurrently([&](int index) {
        auto ordered = index == 0 ? macros : @{@"OFFSET": @2, @"VALUE": @17};
        library[index] = compile_checked(dev, index == 0 ? first : second, ordered);
        pso[index] = pipeline(dev, library[index], "write_value");
    });
    const auto warm = cache_stats();
    CHECK(library[0] == library[1] && pso[0] == pso[1]);
    CHECK(warm.libraries == 1 && warm.pipelines == 1);
    CHECK(warm.library_hits > cold.library_hits && warm.pipeline_hits > cold.pipeline_hits);
    CHECK(run_shader(dev, pso[0]) == 29);

    id<MTLLibrary> changed = compile_checked(dev, first, @{@"VALUE": @21, @"OFFSET": @2});
    CHECK(changed != library[0]);
    CHECK(run_shader(dev, pipeline(dev, changed, "write_value")) == 33);
    id<MTLLibrary> typed = compile_checked(dev, first, @{@"VALUE": @"17", @"OFFSET": @2});
    CHECK(typed != library[0]);
    CHECK(run_shader(dev, pipeline(dev, typed, "write_value")) == 29);

    // Retry the failed requests and the same source path after repairing its dependency.
    write_file(leaf, "#error deliberate compile failure\n");
    const std::string broken = expand(dir, "a.metal");
    const auto before_error = cache_stats();
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::string error;
        CHECK(!compile(dev, broken, macros, &error) && !error.empty());
        error.clear();
        CHECK(!pipeline(dev, library[0], "new_entry", &error) && !error.empty());
    }
    const auto after_error = cache_stats();
    CHECK(after_error.libraries == before_error.libraries && after_error.pipelines == before_error.pipelines);
    CHECK(after_error.library_hits == before_error.library_hits && after_error.pipeline_hits == before_error.pipeline_hits);

    write_file(leaf, "#define ENTRY new_entry\n#define BASE 20\n");
    id<MTLLibrary> repaired = compile_checked(dev, expand(dir, "a.metal"), macros);
    CHECK(repaired != library[0]);
    CHECK(run_shader(dev, pipeline(dev, repaired, "new_entry")) == 39);
    std::filesystem::remove_all(root);
}

static void test_contexts() {
    ozaki_metal_ctx_t *ctx[2] = {};
    const auto cold = cache_stats();
    run_concurrently([&](int index) {
        char error[512] = {};
        ctx[index] = ozaki_metal_create(OZAKI_METAL_TILE_AUTO, error, sizeof(error));
        if (!ctx[index]) std::fprintf(stderr, "Metal context %d: %s\n", index, error);
        CHECK(ctx[index]);
    });
    // Exclude a prepared B, but charge for packing A and the original C.
    using namespace ozaki::gemm;
    ResolvedGemmOptions ro{};
    ozaki_metal_gemm_options_t opts;
    ozaki_metal_gemm_options_init(&opts);
    CHECK(resolve_gemm_options(&opts, ro));
    auto fits = [&](int rows, bool prepared) {
        GemmShape shape{};
        ro.prof_opt.schedule = OZAKI_METAL_SERIAL_PANELS;
        ro.prof_opt.panel_rows = rows;
        CHECK(init_shape(ctx[0], 4096, 512, 192, 16, ro.prof_opt, shape));
        return standard_workspace_fits(ctx[0], {}, shape, 1, ro, prepared, false, false, false, true, 45u << 20);
    };
    CHECK(!fits(4096, true) && fits(2048, true) && !fits(2048, false));
    const auto after_create = cache_stats();
    CHECK(after_create.library_hits > cold.library_hits && after_create.pipeline_hits > cold.pipeline_hits);

    constexpr int n = 64;
    std::vector<double> a(n * n), b(n * n, 3.0), c(n * n);
    for (int i = 0; i < n; ++i) a[i * n + i] = 1.0;
    auto fastmm = [&](ozaki_metal_ctx_t *context) {
        c.assign(n * n, -1.0);
        ozaki_smirnov_info_t info = {};
        CHECK(ozaki_metal_dgemm_fastmm(context, n, n, n, 1.0, a.data(), n, b.data(), n,
                                     0.0, c.data(), n, 16, OZAKI_FASTMM_ALGO_WINOGRAD, &info) == 0);
        CHECK(info.algo_used == OZAKI_FASTMM_ALGO_WINOGRAD && info.winograd_slices_used > 0);
        CHECK(c == b);
    };
    fastmm(ctx[0]);
    const auto after_fastmm = cache_stats();
    std::printf("Concurrent context creation: %zu libraries, %zu PSOs, %zu library hits, %zu PSO hits\n",
                after_create.libraries, after_create.pipelines,
                after_create.library_hits - cold.library_hits, after_create.pipeline_hits - cold.pipeline_hits);
    std::printf("First FastMM: %zu libraries, %zu PSOs, %zu library hits, %zu PSO hits\n",
                after_fastmm.libraries, after_fastmm.pipelines,
                after_fastmm.library_hits - after_create.library_hits,
                after_fastmm.pipeline_hits - after_create.pipeline_hits);
    // FastMM reuses at least the ordinary encode and scaling libraries.
    CHECK(after_fastmm.library_hits >= after_create.library_hits + 2);
    CHECK(after_fastmm.pipeline_hits > after_create.pipeline_hits);
    fastmm(ctx[1]);
    const auto before_destroy = cache_stats();
    ozaki_metal_destroy(ctx[0]);
    const auto survivor = cache_stats();
    CHECK(survivor.libraries == before_destroy.libraries && survivor.pipelines == before_destroy.pipelines);
    fastmm(ctx[1]);
    ozaki_metal_destroy(ctx[1]);
}

// Synthetic device limits exercise large-matrix planning without allocating
// the multi-GiB buffers. Keep an exact boundary on the single-buffer limit.
static void test_complex_workspace() {
    constexpr size_t gib = size_t(1) << 30;
    constexpr auto perf = OZAKI_RESOURCE_PROFILE_PERFORMANCE;
    CHECK(ozaki::z2m_panel_rows(2048, 8192, 14336, 36, 64, 64, 4*gib, 6*gib, perf) == 512);
    CHECK(ozaki::z2m_panel_rows(2048, 8192, 14336, 36, 64, 64, 4*gib, 8*gib, perf) == 2048);
    CHECK(ozaki::z2m_panel_rows(1073, 128, 256, 36, 64, 64, gib, 0, perf) == 1073);
    CHECK(ozaki::z2m_panel_rows(128, 8192, 14336, 36, 64, 64, 4*gib, gib, perf) == 64);

    auto fits = [](int n, uint64_t limit, uint64_t outer, uint64_t rec, bool prepared = false) {
        return ozaki::z4m_preencode_fits(n, n, 24, n, n, 32, prepared, outer, limit,
                                          ozaki::plane_budget(rec, perf));
    };
    constexpr uint64_t c = uint64_t(14336) * 14336 * 24;
    CHECK(!fits(14336, 4*gib, 4*gib, 16*gib));
    CHECK(!fits(14336, c-1, 4*gib, 16*gib));
    CHECK(fits(14336, c, 4*gib, 16*gib));
    CHECK(!fits(14336, c, 7*gib, 16*gib));
    CHECK(!fits(128, gib, UINT64_MAX-16, 0));
    // Four 128x32 planes plus scale vectors, T, C residues and moduli.
    constexpr size_t peak = 4*(24*128*32+512) + (8+24)*128*128 + 256;
    CHECK(fits(128, gib, 3*gib-peak, 4*gib));
    CHECK(!fits(128, gib, 3*gib-peak+1, 4*gib));
    CHECK(fits(128, gib, 3*gib-peak+1, 4*gib, true));

    // At 12K the 4M peak is 19.125 GiB, between the two profile budgets.
    constexpr auto bg = OZAKI_RESOURCE_PROFILE_BACKGROUND, balanced = OZAKI_RESOURCE_PROFILE_BALANCED;
    constexpr int n = 12288;
    constexpr uint64_t rec = 55662788608ULL, outer = 48ULL*n*n + 256;
    CHECK(ozaki::z4m_preencode_fits(n, n, 16, n, n, n, false, outer, 8*gib, ozaki::plane_budget(rec, balanced)));
    CHECK(!ozaki::z4m_preencode_fits(n, n, 16, n, n, n, false, outer, 8*gib, ozaki::plane_budget(rec, bg)));
    CHECK(ozaki::z2m_panel_rows(n, n, n, 36, 64, 64, 8*gib, rec, bg, 16ULL*n*n) == 2048);
    CHECK(!ozaki::z2m_panel_rows(n, n, n, 36, 64, 64, 8*gib, 8*gib, bg));
    // At s=22 the three packed copies force a smaller panel on this device.
    constexpr uint64_t packed = 3ULL * 16 * 4096 * 4096;
    CHECK(ozaki::z2m_panel_rows(4096, 4096, 4096, 44, 64, 64, gib, 5*gib, balanced) == 4096);
    CHECK(ozaki::z2m_panel_rows(4096, 4096, 4096, 44, 64, 64, gib, 5*gib, balanced, packed) == 2048);
    ozaki_fastmm_host::Limits limits{};
    limits.profile = bg;
    limits.recommended = 10*gib;
    limits.cap = 9*gib;
    CHECK(limits.budget() == 3*gib);
    limits.cap = gib;
    CHECK(limits.budget() == gib);
}

int main() {
    test_complex_workspace();
    @autoreleasepool {
        test_missing_diagnostics();
        test_capabilities(MxpMode::BF16);
        test_capabilities(MxpMode::FP8);
        test_source_expansion();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::puts("SKIP: No Metal device available");
            return 0;
        }
        test_compile_cache(dev);
        CHECK(cache_stats().libraries == 0 && cache_stats().pipelines == 0);
        test_contexts();
        CHECK(cache_stats().libraries == 0 && cache_stats().pipelines == 0);
        std::puts("Metal compilation cache tests passed");
    }
    return 0;
}
