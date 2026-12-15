#ifndef OZAKI_FASTMM_PARAMS_METAL_H
#define OZAKI_FASTMM_PARAMS_METAL_H

// These are copied byte-for-byte from the host into Metal constant buffers.
struct ozaki_mtl_smirnov_params_t {
    uint64_t src_base4;         /* starting char4 offset in A_mod/B_mod */
    uint64_t src_plane_stride4; /* char4 stride between slices (multi-slice wave) */
    uint64_t dst_plane_stride4; /* char4 stride between output U/V planes */
    uint64_t p_plane_stride4;   /* uchar4 stride between P planes */
    int32_t  M;                 /* logical M of C_rem */
    int32_t  N;                 /* logical N of C_rem */
    int32_t  mb;                /* sub-block M */
    int32_t  nb;                /* sub-block N */
    int32_t  kb;                /* sub-block K */
    int32_t  src_row_stride4;   /* row stride in char4 of input operand */
    int32_t  slice_begin;       /* first slice index in moduli_u32 / C_rem */
    int32_t  num_slices;        /* odd slices processed concurrently in this wave */
    int32_t  reserved[4];
};

static_assert(sizeof(ozaki_mtl_smirnov_params_t) == 80,
              "ozaki_mtl_smirnov_params_t size mismatch");

struct ozaki_mtl_wino_fused_crt_params_t {
    uint64_t q_plane_stride; /* byte stride between Q7 planes */
    int32_t  M;
    int32_t  N;
    int32_t  m2;
    int32_t  n2;
    int32_t  s;
    int32_t  pad0;
};

static_assert(sizeof(ozaki_mtl_wino_fused_crt_params_t) == 32,
              "ozaki_mtl_wino_fused_crt_params_t size mismatch");

struct ozaki_mtl_fastmm_gemm_params_t {
    uint64_t a_plane_stride; /* byte stride between batch planes in A_ptr */
    uint64_t b_plane_stride; /* byte stride between batch planes in B_ptr */
    uint64_t c_plane_stride; /* byte stride between batch planes in C_rem */
    int32_t  M;
    int32_t  N;
    int32_t  K_pad;
    int32_t  k_offset;
    int32_t  k_len;
    int32_t  accumulate_rem;
    int32_t  swizzle_log2;
    int32_t  pad0;
    int32_t  pad1;
};

static_assert(sizeof(ozaki_mtl_fastmm_gemm_params_t) == 64,
              "ozaki_mtl_fastmm_gemm_params_t size mismatch");

struct ozaki_mtl_wino_build_params_t {
    uint64_t src_base8;        /* starting 8-byte vector index into A_mod / B_mod */
    uint64_t src_plane_stride8;/* 8-byte stride between slices in A_mod / B_mod */
    uint64_t dst_plane_stride8;/* 8-byte stride between output planes */
    int32_t  rows;             /* m2 (for S/A7) or n2 (for T/B7) */
    int32_t  k2_8;             /* k2 >> 3 (k2 is a multiple of 32) */
    int32_t  src_row_stride8;  /* row stride in 8-byte vectors (K_pad >> 3) */
    int32_t  slice_begin;      /* first slice index in moduli_u32 */
    int32_t  num_slices;       /* slices batched in tgid.z */
    uint32_t m_val;            /* single-slice modulus (used by single-expr builders) */
};

static_assert(sizeof(ozaki_mtl_wino_build_params_t) == 48,
              "ozaki_mtl_wino_build_params_t size mismatch");

struct ozaki_mtl_wino_recomb_params_t {
    uint64_t q_plane_stride4;  /* uchar4 stride between Q[0..6] planes */
    int32_t  M;                /* logical M of C_rem */
    int32_t  N;                /* logical N of C_rem */
    int32_t  m2;               /* quadrant M */
    int32_t  n2;               /* quadrant N (multiple of 32) */
    int32_t  slice_begin;      /* first slice index in moduli_u32 & C_rem */
    int32_t  num_slices;       /* slices batched in gid.z */
};

static_assert(sizeof(ozaki_mtl_wino_recomb_params_t) == 32,
              "ozaki_mtl_wino_recomb_params_t size mismatch");

struct ozaki_mtl_wino_gemm_params_t {
    uint64_t a_off;            /* byte offset of slice 0 operand into A_ptr */
    uint64_t b_off;            /* byte offset of slice 0 operand into B_ptr */
    uint64_t a_slice_stride;   /* byte stride between batched slices in A_ptr */
    uint64_t b_slice_stride;   /* byte stride between batched slices in B_ptr */
    uint64_t tmp_slice_stride; /* byte stride between batched slices in T_tmp */
    uint64_t c_plane_off;      /* byte offset of slice_begin into C_rem */
    int32_t  M;                /* logical M of C_rem */
    int32_t  N;                /* logical N of C_rem */
    int32_t  m2;               /* quadrant M (multiple of tile_m) */
    int32_t  n2;               /* quadrant N (multiple of tile_n) */
    int32_t  k2;               /* quadrant K (multiple of 32) */
    int32_t  k_offset;         /* K block start inside [0, k2) */
    int32_t  k_len;            /* K block length (<= safe_k_block) */
    int32_t  a_row_stride;     /* row stride of A operand in int8 elements */
    int32_t  b_row_stride;     /* row stride of B operand in int8 elements */
    int32_t  c_row_off;        /* target quadrant row offset in C_rem (0 or m2) */
    int32_t  c_col_off;        /* target quadrant col offset in C_rem (0 or n2) */
    int32_t  swizzle_log2;     /* tile swizzle log2 */
    int32_t  slice_begin;      /* first slice index in moduli_u32 */
    int32_t  accum_q_in;       /* 0 = single-K; 1 = add Q_acc[r,c] before epilogue */
    int32_t  ep_mode;          /* 0..4 for kblock_epilogue */
    int32_t  pad0;
};

static_assert(sizeof(ozaki_mtl_wino_gemm_params_t) == 112,
              "ozaki_mtl_wino_gemm_params_t size mismatch");

struct ozaki_mtl_wino_wave_params_t {
    uint64_t dst_plane_stride_vec; /* char4 stride */
    int32_t  rows;                 /* logical M (A) or N (B) */
    int32_t  cols;                 /* logical K */
    int32_t  half_rows;            /* m2 (A) or n2 (B) */
    int32_t  half_cols;            /* k2 (multiple of 32) */
    uint32_t vec_stride;           /* A: lda; B: 1 */
    uint32_t elem_stride;          /* A: 1; B: ldb */
    int32_t  slice_begin;          /* complex modulus idx (0..s-1) */
    int32_t  num_slices;           /* # complex moduli */
    uint32_t std_mod_tag;          /* 1 if slice_begin+num_slices <= 18 */
    int32_t  pad0;
    int32_t  pad1;
    int32_t  pad2;
    int32_t  pad3;
};

static_assert(sizeof(ozaki_mtl_wino_wave_params_t) == 64,
              "ozaki_mtl_wino_wave_params_t size mismatch");

#endif
