#include <metal_stdlib>
using namespace metal;

struct LaswpParams {
    uint ld;
    uint first_col;
    uint first_col_count;
    uint second_col;
    uint column_count;
    uint cycle_count;
};

static_assert(sizeof(LaswpParams) == 24, "Unexpected LASWP parameter layout");

/* The host composes LAPACK pivots into disjoint row cycles. Each thread
 * rotates one cycle in one column without intersecting any other thread. */
kernel void ozaki_laswp(
    device uint2 *matrix [[buffer(0)]],
    constant ushort *offsets [[buffer(1)]],
    constant ushort *rows [[buffer(2)]],
    constant LaswpParams &p [[buffer(3)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= p.cycle_count || tid.y >= p.column_count) return;
    const uint column = tid.y < p.first_col_count
        ? p.first_col + tid.y : p.second_col + tid.y - p.first_col_count;
    device uint2 *col = matrix + ulong(column) * p.ld;
    const uint begin = offsets[tid.x];
    const uint end = offsets[tid.x + 1];
    uint row = rows[begin];
    const uint2 saved = col[row];
    for (uint i = begin + 1; i < end; ++i) {
        const uint next = rows[i];
        col[row] = col[next];
        row = next;
    }
    col[row] = saved;
}
