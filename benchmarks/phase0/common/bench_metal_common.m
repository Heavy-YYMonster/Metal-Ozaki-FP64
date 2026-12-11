#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#include "bench_common.h"
#include <AvailabilityMacros.h>
#include <sys/sysctl.h>

extern void bench_fprint_json_string(FILE *fp, const char *s);

static int query_gpu_core_count(void) {
    int cores = -1;
    CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
    if (!match) return -1;
    io_iterator_t iter = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) != KERN_SUCCESS) {
        return -1;
    }
    io_service_t svc = IOIteratorNext(iter);
    while (svc) {
        CFTypeRef prop = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (prop) {
            if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                int32_t v = -1;
                if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt32Type, &v) && v > 0) {
                    cores = (int)v;
                }
            }
            CFRelease(prop);
        }
        IOObjectRelease(svc);
        if (cores > 0) break;
        svc = IOIteratorNext(iter);
    }
    IOObjectRelease(iter);
    return cores;
}

static void query_power_source(char *buf, size_t cap) {
    snprintf(buf, cap, "unknown");
    CFTypeRef blob = IOPSCopyPowerSourcesInfo();
    if (!blob) return;
    CFStringRef ptype = IOPSGetProvidingPowerSourceType(blob);
    if (ptype) {
        if (!CFStringGetCString(ptype, buf, (CFIndex)cap, kCFStringEncodingUTF8)) {
            snprintf(buf, cap, "unknown");
        }
    }
    CFRelease(blob);
}

static void format_sdk_version(char *buf, size_t cap) {
    int raw = (int)__MAC_OS_X_VERSION_MAX_ALLOWED;
    int maj = raw / 10000;
    int min = (raw / 100) % 100;
    int pat = raw % 100;
    if (pat > 0) {
        snprintf(buf, cap, "%d.%d.%d", maj, min, pat);
    } else {
        snprintf(buf, cap, "%d.%d", maj, min);
    }
}

static void sysctl_str(const char *name, char *buf, size_t cap) {
    size_t sz = cap;
    if (sysctlbyname(name, buf, &sz, NULL, 0) != 0) {
        snprintf(buf, cap, "unknown");
    } else {
        buf[cap - 1] = '\0';
    }
}

static int64_t sysctl_i64(const char *name) {
    int64_t val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname(name, &val, &sz, NULL, 0) != 0) {
        return -1;
    }
    if (sz == 4) {
        int32_t v32 = 0;
        memcpy(&v32, &val, 4);
        return (int64_t)v32;
    }
    return val;
}

void bench_print_fingerprint_json(FILE *fp) {
    char cpu_brand[256], os_ver[64], os_build[64];
    sysctl_str("machdep.cpu.brand_string", cpu_brand, sizeof(cpu_brand));
    sysctl_str("kern.osproductversion", os_ver, sizeof(os_ver));
    sysctl_str("kern.osversion", os_build, sizeof(os_build));

    int64_t ncpu = sysctl_i64("hw.ncpu");
    int64_t p_cpus = sysctl_i64("hw.perflevel0.physicalcpu");
    int64_t e_cpus = sysctl_i64("hw.perflevel1.physicalcpu");
    int64_t m_cpus = sysctl_i64("hw.perflevel2.physicalcpu");
    int64_t mem_bytes = sysctl_i64("hw.memsize");

    char sdk_ver[32];
    format_sdk_version(sdk_ver, sizeof(sdk_ver));

    fprintf(fp, "{\n");
    fprintf(fp, "  \"cpu_brand\": ");
    bench_fprint_json_string(fp, cpu_brand);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"ncpu\": %lld,\n", (long long)ncpu);
    fprintf(fp, "  \"perflevel0_cpus\": %lld,\n", (long long)p_cpus);
    fprintf(fp, "  \"perflevel1_cpus\": %lld,\n", (long long)e_cpus);
    fprintf(fp, "  \"perflevel2_cpus\": %lld,\n", (long long)m_cpus);
    fprintf(fp, "  \"mem_bytes\": %lld,\n", (long long)mem_bytes);
    fprintf(fp, "  \"macos_version\": ");
    bench_fprint_json_string(fp, os_ver);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"macos_build\": ");
    bench_fprint_json_string(fp, os_build);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"sdk_version\": ");
    bench_fprint_json_string(fp, sdk_ver);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"clang_version\": ");
    bench_fprint_json_string(fp, __VERSION__);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"metal\": ");
    bench_metal_fingerprint_json(fp);
    fprintf(fp, "\n}");
}

void bench_metal_fingerprint_json(FILE *fp) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(fp, "{\"available\": false}");
            return;
        }
        NSProcessInfo *pi = [NSProcessInfo processInfo];
        const char *thermal = "unknown";
        switch (pi.thermalState) {
            case NSProcessInfoThermalStateNominal: thermal = "nominal"; break;
            case NSProcessInfoThermalStateFair: thermal = "fair"; break;
            case NSProcessInfoThermalStateSerious: thermal = "serious"; break;
            case NSProcessInfoThermalStateCritical: thermal = "critical"; break;
        }
        int apple8 = [dev supportsFamily:MTLGPUFamilyApple8] ? 1 : 0;
        int apple9 = [dev supportsFamily:MTLGPUFamilyApple9] ? 1 : 0;
        int apple10 = 0;
        int metal4 = 0;
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
        if (@available(macOS 26.0, *)) {
            apple10 = [dev supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
            metal4  = [dev supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
        }
#endif
        int gpu_cores = query_gpu_core_count();
        char pwr_src[64];
        query_power_source(pwr_src, sizeof(pwr_src));
        const char *dev_name = dev.name ? dev.name.UTF8String : "unknown";
        fprintf(fp, "{\"available\": true, \"name\": ");
        bench_fprint_json_string(fp, dev_name);
        fprintf(fp,
                ", \"unified_memory\": %s, "
                "\"gpu_core_count\": %d, \"recommended_max_working_set_bytes\": %llu, "
                "\"apple8\": %d, \"apple9\": %d, \"apple10\": %d, \"metal4\": %d, "
                "\"power_source\": ",
                dev.hasUnifiedMemory ? "true" : "false",
                gpu_cores,
                (unsigned long long)dev.recommendedMaxWorkingSetSize,
                apple8, apple9, apple10, metal4);
        bench_fprint_json_string(fp, pwr_src);
        fprintf(fp, ", \"low_power_mode\": %s, \"thermal_state\": ",
                pi.isLowPowerModeEnabled ? "true" : "false");
        bench_fprint_json_string(fp, thermal);
        fprintf(fp, "}");
    }
}

void *bench_metal_create_device(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return (__bridge_retained void *)dev;
}

void bench_metal_release(void *obj) {
    if (obj) {
        id o = (__bridge_transfer id)obj;
        (void)o;
    }
}
