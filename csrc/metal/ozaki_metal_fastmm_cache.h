#ifndef OZAKI_METAL_FASTMM_CACHE_H
#define OZAKI_METAL_FASTMM_CACHE_H

#include "ozaki_metal_fastmm_state.h"
#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <map>
#include <string>
#include <tuple>

namespace ozaki_fastmm_host {

using SmirnovTileKey = std::array<int, 3>;

using SourceDigest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
using SmirnovStateKey = std::tuple<uintptr_t, SmirnovTileKey, std::string, SourceDigest>;

extern __attribute__((visibility("hidden"))) std::mutex g_states_mutex;
extern __attribute__((visibility("hidden"))) std::map<SmirnovStateKey, std::shared_ptr<SmirnovMetalState>> g_states;

} // namespace ozaki_fastmm_host

#endif /* OZAKI_METAL_FASTMM_CACHE_H */
