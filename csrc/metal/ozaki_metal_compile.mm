#include "ozaki_metal_compile.h"

#include "ozaki_metal_common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string_view>
#include <sys/stat.h>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// Sorted triples of macro name, value type, and value bytes.
using MacroKey = std::vector<std::tuple<std::string, std::string, std::string>>;
using Pipelines = std::unordered_map<std::string, id<MTLComputePipelineState>>;

struct LibraryEntry {
    id<MTLDevice> device;
    MTLLanguageVersion version;
    MacroKey macros;
    id<MTLLibrary> library;
    Pipelines pipelines;
};

using Libraries = std::unordered_map<std::string, std::vector<LibraryEntry>>;

struct Cache {
    std::mutex mutex;
    size_t leases = 0;
    Libraries libraries;
#ifdef OZAKI_ENABLE_TEST_HOOKS
    size_t library_hits = 0;
    size_t pipeline_hits = 0;
#endif
};

Cache &compile_cache() {
    // Leave the mutex alive for lease destructors that run during static teardown.
    static auto *const cache = new Cache;
    return *cache;
}

bool copy_utf8(NSString *value, std::string &out) {
    const char *bytes = value.UTF8String;
    if (!bytes) return false;
    out.assign(bytes, [value lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
    return true;
}

// Cache only documented, deterministic failures of this source/device pair.
// Internal errors, resource pressure and absent/unknown diagnostics can clear.
void classify_failure(NSError *error, ozaki_mtl::ProbeStatus *failure) {
    if (!failure) return;
    if ([error.domain isEqualToString:MTLLibraryErrorDomain] &&
        (error.code == MTLLibraryErrorUnsupported || error.code == MTLLibraryErrorCompileFailure ||
         error.code == MTLLibraryErrorFunctionNotFound))
        *failure = ozaki_mtl::ProbeStatus::Unsupported;
#if defined(__MAC_26_4)
    if (@available(macOS 26.4, *)) {
        if ([error.domain isEqualToString:MTLDeviceErrorDomain] && error.code == MTLDeviceErrorNotSupported)
            *failure = ozaki_mtl::ProbeStatus::Unsupported;
    }
#endif
}

bool make_macro_key(NSDictionary<NSString *, NSObject *> *macros, MacroKey &key) {
    key.reserve(macros.count);
    for (NSString *name in macros) {
        std::string name_bytes, type, value_bytes;
        if (![name isKindOfClass:NSString.class] || !copy_utf8(name, name_bytes)) return false;
        NSObject *value = macros[name];
        if ([value isKindOfClass:NSString.class]) {
            type = "string";
            if (!copy_utf8((NSString *)value, value_bytes)) return false;
        } else if ([value isKindOfClass:NSNumber.class]) {
            NSNumber *number = (NSNumber *)value;
            if ([number isMemberOfClass:[[NSNumber numberWithBool:YES] class]]) {
                type = "bool";
                value_bytes = number.boolValue ? "1" : "0";
            } else if ([number isKindOfClass:NSDecimalNumber.class]) {
                type = "decimal";
                if (!copy_utf8(number.stringValue, value_bytes)) return false;
            } else {
                type = number.objCType;
                if (type == @encode(float)) {
                    const float scalar = number.floatValue;
                    value_bytes.assign(reinterpret_cast<const char *>(&scalar), sizeof(scalar));
                } else if (type == @encode(double)) {
                    const double scalar = number.doubleValue;
                    value_bytes.assign(reinterpret_cast<const char *>(&scalar), sizeof(scalar));
                } else if (!copy_utf8(number.stringValue, value_bytes)) {
                    return false;
                }
            }
        } else {
            return false;
        }
        key.emplace_back(std::move(name_bytes), std::move(type), std::move(value_bytes));
    }
    std::sort(key.begin(), key.end());
    return true;
}

Pipelines *find_pipelines(Libraries &libraries, id<MTLLibrary> library) {
    for (auto &[source, entries] : libraries) {
        for (auto &entry : entries) {
            if (entry.library == library) return &entry.pipelines;
        }
    }
    return nullptr;
}

void trim_directive_space(std::string_view &text) {
    text.remove_prefix(std::min(text.find_first_not_of(" \t\r\f\v"), text.size()));
}

bool include_operand(std::string_view &text) {
    trim_directive_space(text);
    if (text.empty() || text.front() != '#') return false;
    text.remove_prefix(1);
    trim_directive_space(text);
    if (text.substr(0, 7) != "include") return false;
    text.remove_prefix(7);
    if (!text.empty() && text.find_first_of(" \t\r\f\v\"<") != 0) return false;
    trim_directive_space(text);
    return true;
}

void track_block_comment(std::string_view line, bool &block) {
    if (!block && line.find("/*") == std::string_view::npos) return;
    char quote = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        const char next = i + 1 < line.size() ? line[i + 1] : '\0';
        if (block) {
            if (c == '*' && next == '/') {
                block = false;
                ++i;
            }
        } else if (quote) {
            if (c == '\\' && next) ++i;
            else if (c == quote) quote = 0;
        } else if (c == '/' && next == '/') {
            return;
        } else if (c == '/' && next == '*') {
            block = true;
            ++i;
        } else if (c == '\'' || c == '"') {
            quote = c;
        }
    }
}

bool parent_header(std::string_view name) {
    return name == "ozaki_metal_shared.h" || name == "ozaki_metal_zgemm_shared.h";
}

bool shader_header(std::string_view name) {
    constexpr std::string_view prefix = "ozaki_", suffix = ".metal.h";
    if (name.size() <= prefix.size() + suffix.size() ||
        name.substr(0, prefix.size()) != prefix ||
        name.substr(name.size() - suffix.size()) != suffix) return false;
    name.remove_prefix(prefix.size());
    name.remove_suffix(suffix.size());
    return name.find_first_not_of(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == std::string_view::npos;
}

bool read_include(const std::string &path, std::string &text, size_t limit) {
    // Keep dependencies in the selected directory, including when a leaf is a symlink.
    const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat info;
    FILE *file = fstat(fd, &info) == 0 && S_ISREG(info.st_mode) ? fdopen(fd, "rb") : nullptr;
    if (!file) close(fd);
    return ozaki_mtl_read_file_str(file, text, limit);
}

// Bound the work even when different guarded headers repeatedly include one another.
constexpr size_t kMaxIncludeDepth = 32;
constexpr size_t kMaxExpandedSourceBytes = 16 * 1024 * 1024;

// Expand dedicated quoted include lines. Metal still handles system includes,
// conditional directives and include guards in the resulting source.
bool expand_includes(const std::string &dir, std::string_view file, std::string_view text,
                     std::vector<std::string_view> &stack, size_t &remaining,
                     std::string &out, std::string *error) {
    stack.push_back(file);
    bool block = false, continued = false;
    size_t line_no = 0;
    while (!text.empty()) {
        const size_t end = text.find('\n');
        const size_t size = end == std::string_view::npos ? text.size() : end + 1;
        const auto line = text.substr(0, end);
        auto operand = line;
        ++line_no;
        if (!block && !continued && include_operand(operand) &&
            (operand.empty() || operand.front() != '<')) {
            const auto fail = [&](const std::string &reason) {
                if (error) *error = std::string(file) + ":" + std::to_string(line_no) + ": " + reason;
                return false;
            };
            const size_t close_quote = operand.find('"', 1);
            if (operand.empty() || operand.front() != '"' || close_quote == std::string_view::npos) {
                return fail("Expected a literal Metal include");
            }
            const auto name = operand.substr(1, close_quote - 1);
            operand.remove_prefix(close_quote + 1);
            trim_directive_space(operand);
            if (!operand.empty() && operand.substr(0, 2) != "//") {
                return fail("Expected a dedicated Metal include line");
            }
            const bool parent = parent_header(name);
            if (!parent && !shader_header(name)) {
                return fail("Unsupported Metal include: " + std::string(name));
            }
            if (std::find(stack.begin(), stack.end(), name) != stack.end()) {
                return fail("Metal include cycle: " + std::string(name));
            }
            if (stack.size() >= kMaxIncludeDepth) return fail("Metal include nesting limit exceeded");
            const std::string path = dir + (parent ? "/../" : "/") + std::string(name);
            std::string header;
            if (!read_include(path, header, remaining)) {
                return fail((parent ? "Cannot read shared header: " : "Cannot read Metal include: ") + path);
            }
            remaining -= header.size();
            if (!expand_includes(dir, name, header, stack, remaining, out, error)) return false;
            out.push_back('\n');
        } else {
            out.append(text.substr(0, size));
            track_block_comment(line, block);
        }
        const size_t last = line.find_last_not_of('\r');
        continued = last != std::string_view::npos && line[last] == '\\';
        text.remove_prefix(size);
    }
    stack.pop_back();
    return true;
}

bool expand_source(const std::string &dir, const char *file, const std::string &raw,
                   std::string &out, std::string *error) {
    if (raw.size() > kMaxExpandedSourceBytes) {
        if (error) *error = "Metal source size limit exceeded";
        return false;
    }
    size_t remaining = kMaxExpandedSourceBytes - raw.size();
    std::vector<std::string_view> stack;
    std::string expanded;
    expanded.reserve(raw.size());
    if (!expand_includes(dir, file, raw, stack, remaining, expanded, error)) return false;
    out.swap(expanded);
    return true;
}

} // namespace

OzakiMetalCompileLease::OzakiMetalCompileLease() {
    Cache &cache = compile_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    ++cache.leases;
}

OzakiMetalCompileLease::OzakiMetalCompileLease(OzakiMetalCompileLease &&other) noexcept
    : active_(std::exchange(other.active_, false)) {}

OzakiMetalCompileLease::~OzakiMetalCompileLease() {
    if (!active_) return;
    Libraries retired;
    Cache &cache = compile_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        if (--cache.leases == 0) retired.swap(cache.libraries);
    }
}

namespace ozaki_mtl {

__attribute__((visibility("hidden")))
bool load_source(const std::string &dir, const char *file, std::string &out, std::string *error) {
    const std::string path = dir + "/" + file;
    std::string raw;
    if (!ozaki_mtl_read_file_str(path, raw)) {
        if (error) *error = "Cannot read Metal shader file: " + path;
        return false;
    }
    return expand_source(dir, file, raw, out, error);
}

bool find_source(const char *file, const char *runtime_dir, std::string &out, std::string *error) {
    std::string raw;
    const std::string dir = ozaki_mtl_find_shader_dir(file, runtime_dir, &raw);
    if (dir.empty()) {
        if (error) *error = std::string("Cannot locate Metal shader file: ") + file;
        return false;
    }
    // Falling through here could combine a runtime's libraries with another tree.
    return expand_source(dir, file, raw, out, error);
}

__attribute__((visibility("hidden")))
id<MTLLibrary> compile(id<MTLDevice> dev, const std::string &source,
                       NSDictionary<NSString *, NSObject *> *macros, std::string *error,
                       MTLLanguageVersion version, ProbeStatus *failure) {
    if (!dev) {
        if (error) *error = "Missing Metal device";
        return nil;
    }

    MacroKey key;
    const bool comparable = make_macro_key(macros, key);
    Cache &cache = compile_cache();
    std::unique_lock<std::mutex> lock(cache.mutex);
    const bool cacheable = comparable && cache.leases != 0;
    if (cacheable) {
        const auto found = cache.libraries.find(source);
        if (found != cache.libraries.end()) {
            for (const auto &entry : found->second) {
                if (entry.device != dev || entry.version != version || entry.macros != key) continue;
#ifdef OZAKI_ENABLE_TEST_HOOKS
                ++cache.library_hits;
#endif
                return entry.library;
            }
        }
    } else {
        lock.unlock();
    }

    NSString *text = [[NSString alloc] initWithBytes:source.data()
                                              length:source.size()
                                            encoding:NSUTF8StringEncoding];
    if (!text) {
        if (error) *error = "Metal source is not valid UTF-8";
        return nil;
    }
    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
    options.languageVersion = version;
    // All entries use Safe, so math mode is invariant within the cache.
    options.mathMode = MTLMathModeSafe;
    options.preprocessorMacros = macros;
    NSError *ns_error = nil;
    id<MTLLibrary> library = [dev newLibraryWithSource:text options:options error:&ns_error];
    if (!library) {
        classify_failure(ns_error, failure);
        if (error && !copy_utf8(ns_error.localizedDescription, *error))
            *error = "Metal library compile failed";
        return nil;
    }
    if (library.device != dev) {
        if (error) *error = "Metal library device mismatch";
        return nil;
    }
    if (cacheable) {
        cache.libraries[source].push_back({dev, version, std::move(key), library, {}});
    }
    return library;
}

__attribute__((visibility("hidden")))
id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                    const char *name, std::string *error, ProbeStatus *failure) {
    if (!dev || !lib || !name || lib.device != dev) {
        if (error) *error = "Invalid Metal pipeline request";
        return nil;
    }
    Cache &cache = compile_cache();
    std::unique_lock<std::mutex> lock(cache.mutex);
    Pipelines *pipelines = find_pipelines(cache.libraries, lib);
    if (pipelines) {
        const auto found = pipelines->find(name);
        if (found != pipelines->end()) {
#ifdef OZAKI_ENABLE_TEST_HOOKS
            ++cache.pipeline_hits;
#endif
            return found->second;
        }
    } else {
        // External libraries are owned by their callers, including standalone scaling.
        lock.unlock();
    }

    NSString *entry = @(name);
    id<MTLFunction> function = entry ? [lib newFunctionWithName:entry] : nil;
    if (!function) {
        if (failure && entry) *failure = ProbeStatus::Unsupported;
        if (error) *error = std::string("Missing function: ") + name;
        return nil;
    }
    NSError *ns_error = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:function error:&ns_error];
    if (!pso) {
        classify_failure(ns_error, failure);
        if (error && !copy_utf8(ns_error.localizedDescription, *error))
            *error = "PSO failed";
        return nil;
    }
    if (pso.device != dev) {
        if (error) *error = "Metal pipeline device mismatch";
        return nil;
    }
    if (pipelines) pipelines->emplace(name, pso);
    return pso;
}

id<MTLLibrary> MxpProgram::library(ProbeStatus &failure) const {
    MTLLanguageVersion version = MTLLanguageVersion4_0;
    if (mode == MxpMode::FP8) {
#if defined(__MAC_27_0)
        if (@available(macOS 27.0, *)) version = MTLLanguageVersion4_1;
#endif
        if (version == MTLLanguageVersion4_0) {
            failure = ProbeStatus::Unsupported;
            return nil;
        }
    }
    const bool debug = std::getenv(debug_env) != nullptr;
    std::string error;
    auto lib = compile(dev, source, macros, debug ? &error : nullptr, version, &failure);
    if (!lib && debug)
        std::fprintf(stderr, "[%s] Metal compile failed (%s): %s\n", debug_env,
                     macros.description.UTF8String ?: "unknown", error.c_str());
    return lib;
}

ProbeStatus MxpProgram::exception_status(NSException *ex) const {
    if (std::getenv(debug_env))
        std::fprintf(stderr, "[%s] Metal exception: %s\n", debug_env, ex.reason.UTF8String ?: "unknown");
    return [ex.name isEqualToString:NSInvalidArgumentException] ? ProbeStatus::Unsupported : ProbeStatus::Unchecked;
}

id<MTLComputePipelineState> MxpProgram::make_pso(id<MTLLibrary> lib, const char *name, ProbeStatus &failure) const {
    const bool debug = std::getenv(debug_env) != nullptr;
    std::string error;
    auto pso = pipeline(dev, lib, name, debug ? &error : nullptr, &failure);
    if (!pso && debug) std::fprintf(stderr, "[%s] PSO failed for %s: %s\n", debug_env, name, error.c_str());
    return pso;
}

#ifdef OZAKI_ENABLE_TEST_HOOKS
__attribute__((visibility("hidden"))) CacheStats cache_stats() {
    Cache &cache = compile_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    CacheStats stats{0, 0, cache.library_hits, cache.pipeline_hits};
    for (const auto &[source, entries] : cache.libraries) {
        stats.libraries += entries.size();
        for (const auto &entry : entries) stats.pipelines += entry.pipelines.size();
    }
    return stats;
}
#endif

} // namespace ozaki_mtl
