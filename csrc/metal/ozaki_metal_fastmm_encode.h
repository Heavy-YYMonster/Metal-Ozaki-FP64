#ifndef OZAKI_METAL_FASTMM_ENCODE_H
#define OZAKI_METAL_FASTMM_ENCODE_H

#include "ozaki_metal_fastmm_state.h"
#include "shaders/ozaki_fastmm_params.metal.h"

namespace ozaki_fastmm_host {

struct View {
    id<MTLBuffer> buffer;
    size_t offset; // bytes
    int stride;    // elements
};

struct Tile {
    Shape d;
    View a, b, c;
    size_t mu_offset, nu_offset;
    bool accumulate;
};

// Real inputs are encoded here, all at once or one wave at a time. Z2M
// inputs are encoded during the scale pass unless they use wave encoding.
__attribute__((visibility("hidden"))) bool encode_products(
    const Runtime &rt, const SmirnovMetalState &st, FastMMCommands &commands,
    const FastMMPlan &plan, const Limits &limits, const Tile &tile, bool complex);

} // namespace ozaki_fastmm_host

#endif
