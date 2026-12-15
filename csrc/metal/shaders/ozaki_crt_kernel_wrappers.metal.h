#ifndef OZAKI_CRT_KERNEL_WRAPPERS_METAL_H
#define OZAKI_CRT_KERNEL_WRAPPERS_METAL_H

#define OZAKI_DEFINE_CONST_VEC4_FAST_KERNELS(S)                                          \
kernel void crt_limb16_const_vec4_s##S##_u2(                                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_limb16_const_vec4_s##S##_body(                                                   \
        reinterpret_cast<device const uchar4 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int4 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col4, n4);                    \
}                                                                                        \
kernel void crt_limb16_const_vec4_s##S##_guarded_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    device const uint32_t *status_flag [[buffer(5)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_limb16_const_vec4_s##S##_body(                                                   \
        reinterpret_cast<device const uchar4 *>(C_rem),                                  \
        mu_A, reinterpret_cast<device const int4 *>(nu_B),                               \
        reinterpret_cast<device uint4 *>(C_out), p.M, row, col4, n4);                    \
}

#define OZAKI_DEFINE_CONST_VEC4_EPILOGUE_KERNELS(S)                                      \
kernel void crt_limb16_const_vec4_epilogue_s##S##_u2(                                    \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false);                                                  \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_s##S##_guarded_u2(                            \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false);                                                  \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_upper_s##S##_u2(                              \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true);                                                   \
}                                                                                        \
kernel void crt_limb16_const_vec4_epilogue_upper_s##S##_guarded_u2(                      \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_epilogue_s##S##_quad(                                                 \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true);                                                   \
}

#define OZAKI_DEFINE_CONST_VEC4_EP_POW2_KERNELS(S)                                       \
kernel void crt_limb16_const_vec4_ep_pow2_s##S##_u2(                                     \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false, out_nf);                                          \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_s##S##_guarded_u2(                             \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 gid [[thread_position_in_grid]])                                               \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    int col4 = (int)gid.x;                                                               \
    int row = (int)gid.y;                                                                \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, false, out_nf);                                          \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_upper_s##S##_u2(                               \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true, out_nf);                                           \
}                                                                                        \
kernel void crt_limb16_const_vec4_ep_pow2_upper_s##S##_guarded_u2(                       \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    uint2 blk = crt_upper_tri_block_xy(tgid.x);                                          \
    int row = (int)(blk.y * 128u + tgid.y * 4u + tid.y);                                 \
    int col4 = (int)(blk.x * 32u + tid.x);                                               \
    int n4 = p.N >> 2;                                                                   \
    if (row >= p.M || col4 >= n4) return;                                                \
    crt_const_vec4_ep_pow2_s##S##_quad(                                                  \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out,                              \
        p.M, row, col4, n4, ep, true, out_nf);                                           \
}

#define OZAKI_DEFINE_CONST_COLMAJOR_EP_POW2_KERNELS(S)                                   \
kernel void crt_limb16_const_colmajor_ep_pow2_s##S##_u2(                                 \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device atomic_uint *out_nf [[buffer(6)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    threadgroup uint2 sh[16][33];                                                        \
    crt_const_colmajor_ep_pow2_s##S##_tile(                                              \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out, p, ep, out_nf, sh, tgid, tid); \
}                                                                                        \
kernel void crt_limb16_const_colmajor_ep_pow2_s##S##_guarded_u2(                         \
    device const uint8_t *C_rem [[buffer(0)]],                                           \
    device const int32_t *mu_A [[buffer(1)]],                                            \
    device const int32_t *nu_B [[buffer(2)]],                                            \
    device uint2 *C_out [[buffer(3)]],                                                   \
    constant ozaki_mtl_crt_params_t &p [[buffer(4)]],                                    \
    constant ozaki_mtl_crt_epilogue_t &ep [[buffer(5)]],                                 \
    device const uint32_t *status_flag [[buffer(6)]],                                    \
    device atomic_uint *out_nf [[buffer(7)]],                                            \
    uint2 tgid [[threadgroup_position_in_grid]],                                         \
    uint2 tid [[thread_position_in_threadgroup]])                                        \
{                                                                                        \
    if (status_flag[0] != 0u) return;                                                    \
    threadgroup uint2 sh[16][33];                                                        \
    crt_const_colmajor_ep_pow2_s##S##_tile(                                              \
        reinterpret_cast<device const uchar4 *>(C_rem), mu_A,                            \
        reinterpret_cast<device const int4 *>(nu_B), C_out, p, ep, out_nf, sh, tgid, tid); \
}

#endif
