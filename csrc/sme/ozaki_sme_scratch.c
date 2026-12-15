#include "ozaki_sme_util.h"
#include "ozaki_zgemm.h"

static const size_t element_size[] = {
    [SME_PANEL] = sizeof(double),
    [SME_ZGEMM] = sizeof(double),
    [SME_ZPANEL] = sizeof(ozaki_complex64_t),
    [SME_CPANEL] = sizeof(float),
};

#if OZAKI_SME_HAVE_GCD_NEON
struct sme_cache {
    pthread_mutex_t mutex;
    void *data;
    size_t capacity;
    bool closed;
};

static sme_cache slots[] = {
    [SME_PANEL] = {.mutex = PTHREAD_MUTEX_INITIALIZER},
    [SME_ZGEMM] = {.mutex = PTHREAD_MUTEX_INITIALIZER},
    [SME_ZPANEL] = {.mutex = PTHREAD_MUTEX_INITIALIZER},
    [SME_CPANEL] = {.mutex = PTHREAD_MUTEX_INITIALIZER},
};

static void close_caches(void) {
    if (!ozaki_cpu_in_owner_process()) return;
    for (size_t i = 0; i < sizeof(slots) / sizeof(*slots); ++i) {
        sme_cache *slot = &slots[i];
        pthread_mutex_lock(&slot->mutex);
        free(slot->data);
        slot->data = NULL;
        slot->closed = true;
        pthread_mutex_unlock(&slot->mutex);
    }
}

static bool cache_enabled;

__attribute__((constructor))
static void init_caches(void) {
    cache_enabled = atexit(close_caches) == 0;
}

static void *aligned_buffer(sme_scratch_kind kind, size_t bytes) {
    void *p = NULL;
    const size_t align = kind == SME_PANEL ? 128 : 64;
    return posix_memalign(&p, align, bytes) == 0 ? p : NULL;
}
#endif

void *sme_borrow(sme_scratch_kind kind, size_t count, sme_cache **lease) {
    *lease = NULL;
    if (!count || count > SIZE_MAX / element_size[kind]) return NULL;
    const size_t bytes = count * element_size[kind];
#if OZAKI_SME_HAVE_GCD_NEON
    /* Reuse the largest packed panel. Nested calls, concurrent solves and
     * post-fork callers get their own allocation, without blocking. */
    sme_cache *slot = &slots[kind];
    if (cache_enabled && ozaki_cpu_in_owner_process() && pthread_mutex_trylock(&slot->mutex) == 0) {
        if (!slot->closed && bytes > slot->capacity) {
            void *grown = aligned_buffer(kind, bytes);
            if (grown) {
                free(slot->data);
                slot->data = grown;
                slot->capacity = bytes;
            }
        }
        if (!slot->closed && bytes <= slot->capacity) {
            *lease = slot;
            return slot->data;
        }
        pthread_mutex_unlock(&slot->mutex);
    }
    return aligned_buffer(kind, bytes);
#else
    return malloc(bytes);
#endif
}

void sme_release(void *p, sme_cache *lease) {
#if OZAKI_SME_HAVE_GCD_NEON
    if (lease) {
        pthread_mutex_unlock(&lease->mutex);
        return;
    }
#else
    (void)lease;
#endif
    free(p);
}
