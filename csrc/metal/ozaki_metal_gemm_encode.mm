#include "ozaki_metal_gemm_encode.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

using namespace ozaki::gemm;

static bool dispatch_product(
    id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso, MTLSize grid, MTLSize threads,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, id<MTLBuffer> moduli,
    const ozaki_mtl_gemm_params_t &p, id<MTLBuffer> status_flag) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:c offset:0 atIndex:2];
    if (moduli) [enc setBuffer:moduli offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:moduli ? 4 : 3];
    if (status_flag && moduli) [enc setBuffer:status_flag offset:0 atIndex:5];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:threads];
    [enc endEncoding];
    return true;
}

bool ozaki_metal_encode_raw_k_block(
    id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso, int sm, int sn, int nsg, int batch,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, const ozaki_mtl_gemm_params_t &p) {
    return dispatch_product(cb, pso, MTLSizeMake(p.N_pad / sn, p.M_pad / sm, batch),
                            MTLSizeMake(pso.threadExecutionWidth * nsg, 1, 1),
                            a, b, c, nil, p, nil);
}

bool ozaki::gemm::encode_safe_k_blocks(
    const ozaki_metal_ctx_t *ctx, const ActiveTile &tile, id<MTLCommandBuffer> cb, int batch, int kb,
    id<MTLBuffer> a, id<MTLBuffer> b, id<MTLBuffer> c, id<MTLBuffer> moduli,
    ozaki_mtl_gemm_params_t p, id<MTLBuffer> status_flag, ProductMode mode,
    bool record_pso, id<MTLBuffer> raw_scratch) {
    if (!cb || kb <= 0 || (!ctx && raw_scratch)) return false;
    const bool fused_mod = moduli && !raw_scratch;
    const bool initial_accumulate = mode == ProductMode::Accumulate;
    const bool aligned = p.M == p.M_pad && p.N == p.N_pad && p.K_pad <= kb;
    id<MTLComputePipelineState> pso = nil;
    const char *pso_name = "";
    if (mode == ProductMode::Upper || mode == ProductMode::Lower) {
        if (!fused_mod) return false;
        // SYRK uses a full swizzled grid. The shader masks inactive tiles.
        p.pad_swizzle = 0;
        const bool upper = mode == ProductMode::Upper;
        auto base = upper ? tile.pso_mod_u8_syrk_upper : tile.pso_mod_u8_syrk_lower;
        auto exact = upper ? tile.pso_mod_u8_syrk_upper_aligned : tile.pso_mod_u8_syrk_lower_aligned;
        if (status_flag) {
            base = upper ? tile.pso_mod_u8_syrk_upper_guarded : tile.pso_mod_u8_syrk_lower_guarded;
            if (!base) return false;
            exact = upper ? tile.pso_mod_u8_syrk_upper_aligned_guarded
                          : tile.pso_mod_u8_syrk_lower_aligned_guarded;
        }
        if (aligned && exact) {
            pso = exact;
            pso_name = upper
                ? (status_flag ? "mpp_int8_gemm_mod_u8_syrk_upper_aligned_guarded"
                               : "mpp_int8_gemm_mod_u8_syrk_upper_aligned")
                : (status_flag ? "mpp_int8_gemm_mod_u8_syrk_lower_aligned_guarded"
                               : "mpp_int8_gemm_mod_u8_syrk_lower_aligned");
        } else {
            pso = base;
            pso_name = upper
                ? (status_flag ? "mpp_int8_gemm_mod_u8_syrk_upper_guarded"
                               : "mpp_int8_gemm_mod_u8_syrk_upper")
                : (status_flag ? "mpp_int8_gemm_mod_u8_syrk_lower_guarded"
                               : "mpp_int8_gemm_mod_u8_syrk_lower");
        }
    } else if (fused_mod) {
        if (status_flag && !tile.pso_mod_u8_guarded) return false;
        if (aligned && !initial_accumulate &&
            (status_flag ? tile.pso_mod_u8_aligned_guarded : tile.pso_mod_u8_aligned)) {
            pso = status_flag ? tile.pso_mod_u8_aligned_guarded : tile.pso_mod_u8_aligned;
            pso_name = status_flag ? "mpp_int8_gemm_mod_u8_aligned_guarded"
                                   : "mpp_int8_gemm_mod_u8_aligned";
        } else if (aligned && initial_accumulate &&
                   (status_flag ? tile.pso_mod_u8_aligned_accum_guarded
                                : tile.pso_mod_u8_aligned_accum)) {
            pso = status_flag ? tile.pso_mod_u8_aligned_accum_guarded
                              : tile.pso_mod_u8_aligned_accum;
            pso_name = status_flag ? "mpp_int8_gemm_mod_u8_aligned_accum_guarded"
                                   : "mpp_int8_gemm_mod_u8_aligned_accum";
        } else {
            pso = status_flag ? tile.pso_mod_u8_guarded : tile.pso_mod_u8;
            pso_name = status_flag ? "mpp_int8_gemm_mod_u8_guarded"
                                   : "mpp_int8_gemm_mod_u8";
        }
    } else {
        if (status_flag) return false;
        if (aligned && !initial_accumulate && tile.pso_raw_block_aligned) {
            pso = tile.pso_raw_block_aligned;
            pso_name = "mpp_int8_gemm_raw_block_aligned";
        } else {
            pso = tile.pso_raw_block;
            pso_name = "mpp_int8_gemm_raw_block";
        }
    }
    if (!pso) return false;
    const MTLSize grid = MTLSizeMake(p.N_pad / tile.sn, p.M_pad / tile.sm, batch);
    const MTLSize threads = MTLSizeMake(pso.threadExecutionWidth * tile.nsg, 1, 1);
    id<MTLBuffer> gemm_output = raw_scratch ?: c;
    for (int k0 = 0; k0 < p.K_pad; k0 += p.k_len) {
        p.k_offset = k0;
        p.k_len = std::min(kb, p.K_pad - k0);
        p.accumulate_rem = (initial_accumulate || (k0 != 0)) ? 1 : 0;
        if (!dispatch_product(cb, pso, grid, threads, a, b, gemm_output,
                              fused_mod ? moduli : nil, p, status_flag)) return false;
        if (raw_scratch) {
            if (!ctx->pso_reduce_i32 || ctx->pso_reduce_i32.maxTotalThreadsPerThreadgroup < 256) {
                return false;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return false;
            [enc setComputePipelineState:ctx->pso_reduce_i32];
            [enc setBuffer:raw_scratch offset:0 atIndex:0];
            [enc setBuffer:c offset:0 atIndex:1];
            [enc setBuffer:moduli offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(p.N, p.M, batch)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
    }
    if (record_pso && ctx) {
        ctx->last_gemm_pso_name = pso_name;
    }
    return true;
}

bool ozaki::gemm::ensure_dummy_scale_bufs(ozaki_metal_ctx_t *ctx) {
    if (!ctx || !ctx->dev) return false;
    if (!ctx->buf_dummy_zero_f64) {
        ctx->buf_dummy_zero_f64 = [ctx->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!ctx->buf_dummy_zero_f64) return false;
        memset(ctx->buf_dummy_zero_f64.contents, 0, 256);
    }
    if (!ctx->buf_dummy_nu) {
        ctx->buf_dummy_nu = [ctx->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!ctx->buf_dummy_nu) return false;
        memset(ctx->buf_dummy_nu.contents, 0, 256);
    }
    return true;
}

static bool valid_moduli(int batch, const uint16_t *moduli) {
    if (batch <= 0 || batch > OZAKI_MTL_MAX_MODULI || !moduli) return false;
    for (int t = 0; t < batch; ++t) {
        if (moduli[t] < 2U || moduli[t] > 256U) return false;
    }
    return true;
}

bool ozaki::gemm::valid_moduli_table(const ozaki_moduli_table_t *table) {
    if (!table || !valid_moduli(table->s, table->m)) return false;
    if (table->M_nlimbs < 1 || table->M_nlimbs >= OZAKI_MTL_MAX_LIMBS) return false;
    if (table->M_half_nlimbs < 0 || table->M_half_nlimbs > table->M_nlimbs) return false;
    for (int t = 0; t < table->s; ++t) {
        if (table->Mi_yi_nlimbs[t] < 0 || table->Mi_yi_nlimbs[t] > table->M_nlimbs) return false;
    }
    return true;
}

void ozaki::gemm::encode_cpu_padded(int rows, int cols, int rows_pad, int cols_pad, size_t row_stride,
                              size_t col_stride, const double *x, const int32_t *shifts,
                              const ozaki_moduli_table_t *table, int8_t *out) {
    const size_t plane = (size_t)rows_pad * cols_pad;
    const int s = table->s;
    if (rows != rows_pad || cols != cols_pad) memset(out, 0, (size_t)s * plane);
    const int chunk = 16;
    ozaki_cpu_dispatch_apply(((size_t)rows + chunk - 1) / chunk, ^(size_t task) {
        const int row0 = (int)(task * chunk);
        const int row_end = row0 + std::min(chunk, rows - row0);
        for (int row = row0; row < row_end; ++row) {
            const double *in = x + (size_t)row * row_stride;
            for (int col = 0; col < cols; ++col) {
                int8_t encoded[OZAKI_MAX_MODULI] = {};
                ozaki_u32pair_encode_elem(ozaki_f64_to_u32pair(in[(size_t)col * col_stride]),
                                           shifts[row], s, table->m, encoded, nullptr, nullptr, nullptr);
                for (int t = 0; t < s; ++t) {
                    out[(size_t)t * plane + (size_t)row * cols_pad + col] = encoded[t];
                }
            }
        }
    });
}

static bool encode_crt_gpu(const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                            const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
                            const PanelSlice &panel,
                            const ozaki_mtl_crt_params_t &p,
                            id<MTLBuffer> nu_buf = nil,
                            size_t nu_offset = 0) {
    id<MTLComputePipelineState> pso = ctx->pso_crt_limb16;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:ctx->buf_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
    [enc setBuffer:(nu_buf ? nu_buf : ctx->buf_nu) offset:nu_offset atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(p.N, p.M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    return true;
}

static inline bool env_crt_high_s_vec2() {
    const char *v = getenv("OZAKI_CRT_HIGH_S_VEC2");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F');
}

/* Lazy high-s (s in {19..24}) CRT library compiler (called under ctx->mutex)
 * so ozaki_metal_create() compiles only lib_crt (s <= 18) and chdir("/") after
 * context creation remains safe via canonical ctx->shader_dir. */
static id<MTLLibrary> compile_crt_high_s_lib(const ozaki_metal_ctx_t *ctx) {
    if (ctx->shader_dir.empty()) return nil;
    std::string src;
    if (!ozaki_mtl::load_source(ctx->shader_dir, "ozaki_crt_high_s.metal", src)) {
        return nil;
    }
    return ozaki_mtl::compile(ctx->dev, src);
}

id<MTLComputePipelineState> ozaki_metal_ctx::crt(CrtKernel kernel, int index, bool guarded) const {
    if (index < 0 || index >= kConstCrtSlots || kernel == CrtKernel::Count) return nil;
    const bool high = index >= kLowSConstCrtSlots;
    if (!high && kernel == CrtKernel::Vec2) return nil;
    const int kind = static_cast<int>(kernel);
    auto &slot = crt_cache[kind][index][guarded];
    if (slot) return slot;
    id<MTLLibrary> library = high ? lib_crt_high_s : lib_crt;
    if (high && !library) library = compile_crt_high_s_lib(this);
    if (!library) return nil;

    static constexpr const char *names[] = {
        "vec4", "vec4_ep_pow2", "vec4_ep_pow2_upper", "vec4_epilogue",
        "vec4_epilogue_upper", "colmajor_ep_pow2", "vec2"
    };
    static_assert(sizeof(names) / sizeof(*names) == static_cast<int>(CrtKernel::Count));
    char name[80];
    const int s = index + (index < 5 ? 8 : 9);
    std::snprintf(name, sizeof(name), "crt_limb16_const_%s_s%d%s_u2", names[kind], s,
                  guarded ? "_guarded" : "");
    slot = ozaki_mtl::pipeline(dev, library, name);
    if (slot && high && !lib_crt_high_s) lib_crt_high_s = library;
    return slot;
}

bool ozaki::gemm::encode_crt_fast_gpu(const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
                                const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
                                const PanelSlice &panel,
                                const ozaki_mtl_crt_params_t &p,
                                id<MTLBuffer> status_flag,
                                id<MTLBuffer> nu_buf,
                                id<MTLBuffer> mu_buf,
                                size_t nu_offset) {
    id<MTLBuffer> active_mu = mu_buf ? mu_buf : ctx->buf_mu;
    id<MTLBuffer> active_nu = nu_buf ? nu_buf : ctx->buf_nu;
    const bool std_limbs = is_std_const_crt_limbs(p.s, p.M_nlimbs);
    const bool std_limbs_vec2 = (p.s == 14 && p.M_nlimbs == 7) ||
                                (p.s == 15 && p.M_nlimbs == 8) ||
                                (p.s == 16 && p.M_nlimbs == 8);
    const bool std_mod_match = std_limbs && (standard_moduli_tag(p.s, p.m) == (uint32_t)p.s);
    const bool can_const_vec4 = (p.M > 0) && (p.N >= 4) &&
                                ((p.N & 3) == 0) && ((c_offset & 15u) == 0u) &&
                                ((nu_offset & 15u) == 0u) && std_mod_match;
    const bool can_const_vec2_high_s = (p.s >= 19 && p.s <= 24) &&
                                       (p.M > 0) && (p.N >= 2) && ((p.N & 1) == 0) &&
                                       ((c_offset & 15u) == 0u) && ((nu_offset & 7u) == 0u) &&
                                       std_mod_match;
    const bool prefer_high_s_vec2 = can_const_vec2_high_s && env_crt_high_s_vec2();
    const bool can_vec2 = (p.M > 0) && (p.N >= 2) &&
                          ((p.N & 1) == 0) && ((c_offset & 15u) == 0u) &&
                          ((nu_offset & 7u) == 0u) && std_limbs_vec2;
    const int s_idx = const_crt_slot_index(p.s);
    if (status_flag) {
        if (!ctx->pso_crt_limb16_fast_guarded) return false;
        id<MTLComputePipelineState> pso_cv2 = prefer_high_s_vec2
            ? ctx->crt(CrtKernel::Vec2, s_idx, true) : nil;
        bool use_const_vec2 = prefer_high_s_vec2 && pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
        id<MTLComputePipelineState> pso_v4 = (!use_const_vec2 && can_const_vec4)
            ? ctx->crt(CrtKernel::Vec4, s_idx, true) : nil;
        const bool use_vec4 = !use_const_vec2 && can_const_vec4 && pso_v4 &&
                              pso_v4.maxTotalThreadsPerThreadgroup >= 128;
        if (!use_const_vec2 && !use_vec4 && can_const_vec2_high_s && !prefer_high_s_vec2) {
            pso_cv2 = ctx->crt(CrtKernel::Vec2, s_idx, true);
            use_const_vec2 = pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
        }
        const bool use_vec2 = !use_const_vec2 && !use_vec4 && can_vec2 &&
                              ctx->pso_crt_limb16_fast_vec2_guarded &&
                              ctx->pso_crt_limb16_fast_vec2_guarded.maxTotalThreadsPerThreadgroup >= 256;
        id<MTLComputePipelineState> pso = use_const_vec2
            ? pso_cv2
            : (use_vec4 ? pso_v4
                        : (use_vec2 ? ctx->pso_crt_limb16_fast_vec2_guarded : ctx->pso_crt_limb16_fast_guarded));
        const NSUInteger min_tg = (use_const_vec2 || use_vec4) ? 128 : 256;
        if (pso.maxTotalThreadsPerThreadgroup < min_tg) return false;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
        [enc setBuffer:active_nu offset:nu_offset atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBuffer:status_flag offset:0 atIndex:5];
        if (use_const_vec2 || use_vec4) {
            const NSUInteger gx = use_const_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)(p.N >> 2);
            const MTLSize tg = (gx >= 128) ? MTLSizeMake(128, 1, 1) : MTLSizeMake(32, 4, 1);
            [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1) threadsPerThreadgroup:tg];
        } else {
            const NSUInteger gx = use_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)p.N;
            [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        [enc endEncoding];
        return true;
    }
    if (!ctx->pso_crt_limb16_fast) {
        return encode_crt_gpu(ctx, cb, w, c_buf, c_offset, panel, p, active_nu, nu_offset);
    }
    id<MTLComputePipelineState> pso_cv2 = prefer_high_s_vec2
        ? ctx->crt(CrtKernel::Vec2, s_idx, false) : nil;
    bool use_const_vec2 = prefer_high_s_vec2 && pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
    id<MTLComputePipelineState> pso_v4 = (!use_const_vec2 && can_const_vec4)
        ? ctx->crt(CrtKernel::Vec4, s_idx, false) : nil;
    const bool use_vec4 = !use_const_vec2 && can_const_vec4 && pso_v4 &&
                          pso_v4.maxTotalThreadsPerThreadgroup >= 128;
    if (!use_const_vec2 && !use_vec4 && can_const_vec2_high_s && !prefer_high_s_vec2) {
        pso_cv2 = ctx->crt(CrtKernel::Vec2, s_idx, false);
        use_const_vec2 = pso_cv2 && pso_cv2.maxTotalThreadsPerThreadgroup >= 128;
    }
    const bool use_vec2 = !use_const_vec2 && !use_vec4 && can_vec2 &&
                          ctx->pso_crt_limb16_fast_vec2 &&
                          ctx->pso_crt_limb16_fast_vec2.maxTotalThreadsPerThreadgroup >= 256;
    id<MTLComputePipelineState> pso = use_const_vec2
        ? pso_cv2
        : (use_vec4 ? pso_v4
                    : (use_vec2 ? ctx->pso_crt_limb16_fast_vec2 : ctx->pso_crt_limb16_fast));
    const NSUInteger min_tg = (use_const_vec2 || use_vec4) ? 128 : 256;
    if (pso.maxTotalThreadsPerThreadgroup < min_tg) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
    [enc setBuffer:active_nu offset:nu_offset atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    if (use_const_vec2 || use_vec4) {
        const NSUInteger gx = use_const_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)(p.N >> 2);
        const MTLSize tg = (gx >= 128) ? MTLSizeMake(128, 1, 1) : MTLSizeMake(32, 4, 1);
        [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1) threadsPerThreadgroup:tg];
    } else {
        const NSUInteger gx = use_vec2 ? (NSUInteger)(p.N >> 1) : (NSUInteger)p.N;
        [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1)
       threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }
    [enc endEncoding];
    return true;
}

static bool dispatch_operand_strided_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    int rows, int cols, int rows_pad, int cols_pad, int s,
    id<MTLBuffer> input, size_t input_offset,
    uint32_t vec_stride, uint32_t elem_stride,
    id<MTLBuffer> shifts, size_t shifts_offset, id<MTLBuffer> output,
    id<MTLBuffer> status_flag = nil) {
    uint32_t std_tag = 0u;
    if (const_crt_slot_index(s) >= 0 && ctx->buf_moduli && ctx->buf_moduli.contents &&
        ctx->buf_moduli.length >= (size_t)s * sizeof(uint32_t)) {
        std_tag = standard_moduli_tag(
            s, static_cast<const uint32_t *>(ctx->buf_moduli.contents));
    }
    const ozaki_mtl_encode_strided_params_t ep = {
        rows, cols, rows_pad, cols_pad, s, (int32_t)std_tag, vec_stride, elem_stride
    };
    const bool can_vec4 = ((cols_pad & 3) == 0);
    if (elem_stride == 1u) {
        id<MTLComputePipelineState> pso = status_flag
            ? ctx->pso_encode_direct_vec4_guarded : ctx->pso_encode_direct_vec4;
        if (can_vec4 && pso && pso.maxTotalThreadsPerThreadgroup >= 128) {
            const NSUInteger cols_c4 = (NSUInteger)(cols_pad >> 2);
            [enc setComputePipelineState:pso];
            [enc setBuffer:input offset:input_offset atIndex:0];
            [enc setBuffer:shifts offset:shifts_offset atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];
            [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((cols_c4 + 31) / 32,
                                                  ((NSUInteger)rows_pad + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            return true;
        }
        if (status_flag) return false;
        if (!ctx->pso_encode_direct_strided ||
            ctx->pso_encode_direct_strided.maxTotalThreadsPerThreadgroup < 256) return false;
        [enc setComputePipelineState:ctx->pso_encode_direct_strided];
        [enc setBuffer:input offset:input_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 15) / 16,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    id<MTLComputePipelineState> pso_tr128 = status_flag
        ? ctx->pso_encode_trans_vec4_128_guarded : ctx->pso_encode_trans_vec4_128;
    if (can_vec4 && pso_tr128 && pso_tr128.maxTotalThreadsPerThreadgroup >= 256) {
        [enc setComputePipelineState:pso_tr128];
        [enc setBuffer:input offset:input_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 127) / 128,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        return true;
    }
    if (status_flag) return false;
    if (can_vec4 && ctx->pso_encode_trans_vec4 &&
        ctx->pso_encode_trans_vec4.maxTotalThreadsPerThreadgroup >= 256) {
        [enc setComputePipelineState:ctx->pso_encode_trans_vec4];
        [enc setBuffer:input offset:input_offset atIndex:0];
        [enc setBuffer:shifts offset:shifts_offset atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 63) / 64,
                                              ((NSUInteger)rows_pad + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        return true;
    }
    if (!ctx->pso_encode_trans_strided ||
        ctx->pso_encode_trans_strided.maxTotalThreadsPerThreadgroup < 256) return false;
    [enc setComputePipelineState:ctx->pso_encode_trans_strided];
    [enc setBuffer:input offset:input_offset atIndex:0];
    [enc setBuffer:shifts offset:shifts_offset atIndex:1];
    [enc setBuffer:output offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)cols_pad + 15) / 16,
                                          ((NSUInteger)rows_pad + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    return true;
}

bool ozaki::gemm::encode_ab_concurrent_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    int b_rows, int b_cols, int b_rows_pad, int b_cols_pad, int s,
    id<MTLBuffer> b_in, size_t b_off, uint32_t b_vec, uint32_t b_elem,
    id<MTLBuffer> b_shifts, size_t b_shifts_off, id<MTLBuffer> b_out,
    int a_rows, int a_cols, int a_rows_pad, int a_cols_pad,
    id<MTLBuffer> a_in, size_t a_off, uint32_t a_vec, uint32_t a_elem,
    id<MTLBuffer> a_shifts, size_t a_shifts_off, id<MTLBuffer> a_out,
    id<MTLBuffer> status_flag) {
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!enc) return false;
    const bool ok_b = dispatch_operand_strided_enc(
        ctx, enc, b_rows, b_cols, b_rows_pad, b_cols_pad, s,
        b_in, b_off, b_vec, b_elem, b_shifts, b_shifts_off, b_out, status_flag);
    const bool ok_a = ok_b && dispatch_operand_strided_enc(
        ctx, enc, a_rows, a_cols, a_rows_pad, a_cols_pad, s,
        a_in, a_off, a_vec, a_elem, a_shifts, a_shifts_off, a_out, status_flag);
    [enc endEncoding];
    return ok_a;
}

bool ozaki::gemm::all_finite_lower_strided(
    int N, const double *p, size_t row_stride, size_t col_stride) {
    if (col_stride > row_stride) {
        for (int col = 0; col < N; ++col) {
            const size_t col_off = (size_t)col * col_stride;
            for (int row = col; row < N; ++row) {
                if (!std::isfinite(p[(size_t)row * row_stride + col_off])) {
                    return false;
                }
            }
        }
    } else {
        for (int row = 0; row < N; ++row) {
            const size_t row_off = (size_t)row * row_stride;
            for (int col = 0; col <= row; ++col) {
                if (!std::isfinite(p[row_off + (size_t)col * col_stride])) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool ozaki::gemm::encode_crt_epilogue_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const PanelSlice &panel,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> status_flag, id<MTLBuffer> nu_buf,
    id<MTLBuffer> mu_buf, bool *out_nf_tracked,
    size_t nu_offset) {
    if (out_nf_tracked) *out_nf_tracked = false;
    id<MTLBuffer> active_mu = mu_buf ? mu_buf : ctx->buf_mu;
    id<MTLBuffer> active_nu = nu_buf ? nu_buf : ctx->buf_nu;
    const int s_idx = const_crt_slot_index(p.s);
    const bool can_const_vec4 = (ep.c_col_stride == 1u) &&
                                (p.M > 0) && (p.N >= 4) && ((p.N & 3) == 0) &&
                                ((nu_offset & 15u) == 0u) &&
                                (s_idx >= 0) && is_std_const_crt_limbs(p.s, p.M_nlimbs) &&
                                (standard_moduli_tag(p.s, p.m) == (uint32_t)p.s);
    const bool pow2_ep = (ep.alpha_kind == OZAKI_ALPHA_ONE || ep.alpha_kind == OZAKI_ALPHA_POW2) &&
                         (ep.beta_kind <= 2);
    id<MTLComputePipelineState> pso_v4 = can_const_vec4
        ? ctx->crt(pow2_ep ? CrtKernel::PowerOfTwo : CrtKernel::General, s_idx, status_flag != nil)
        : nil;
    if (can_const_vec4 && pso_v4 && pso_v4.maxTotalThreadsPerThreadgroup >= 128) {
        ozaki_mtl_crt_epilogue_t ep_local = ep;
        ep_local.pad0 = ((ep.c_row_stride & 1u) == 0u && (c_offset & 15u) == 0u) ? 1 : 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso_v4];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
        [enc setBuffer:active_nu offset:nu_offset atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&ep_local length:sizeof(ep_local) atIndex:5];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
        if (pow2_ep) {
            [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
            if (out_nf_tracked) *out_nf_tracked = true;
        }
        const NSUInteger gx = (NSUInteger)(p.N >> 2);
        const MTLSize tg = (gx >= 128) ? MTLSizeMake(128, 1, 1) : MTLSizeMake(32, 4, 1);
        [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)p.M, 1) threadsPerThreadgroup:tg];
        [enc endEncoding];
        return true;
    }
    const bool can_const_colmajor =
        pow2_ep &&
        (ep.c_row_stride == 1u) && (ep.c_col_stride >= (uint32_t)p.M) &&
        (p.M > 0) && (p.N >= 4) && ((p.N & 3) == 0) &&
        ((nu_offset & 15u) == 0u) &&
        (s_idx >= 0) && is_std_const_crt_limbs(p.s, p.M_nlimbs) &&
        (standard_moduli_tag(p.s, p.m) == (uint32_t)p.s);
    id<MTLComputePipelineState> pso_col = can_const_colmajor
        ? ctx->crt(CrtKernel::ColumnPowerOfTwo, s_idx, status_flag != nil)
        : nil;
    if (can_const_colmajor && pso_col && pso_col.maxTotalThreadsPerThreadgroup >= 128) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso_col];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
        [enc setBuffer:active_nu offset:nu_offset atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
        if (out_nf_tracked) *out_nf_tracked = true;
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)p.N + 15u) / 16u,
                                              ((NSUInteger)p.M + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(4, 32, 1)];
        [enc endEncoding];
        return true;
    }
    id<MTLComputePipelineState> pso = status_flag
        ? ctx->pso_crt_limb16_epilogue_guarded : ctx->pso_crt_limb16_epilogue;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:active_mu offset:(size_t)panel.row_begin * sizeof(int32_t) atIndex:1];
    [enc setBuffer:active_nu offset:nu_offset atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) {
        [enc setBuffer:status_flag offset:0 atIndex:6];
        if (pso == ctx->pso_crt_limb16_epilogue_guarded) {
            [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:7];
            if (out_nf_tracked) *out_nf_tracked = true;
        }
    }
    [enc dispatchThreads:MTLSizeMake(p.N, p.M, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

bool ozaki::gemm::encode_crt_epilogue_lower_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> status_flag, bool *out_nf_tracked) {
    if (out_nf_tracked) *out_nf_tracked = false;
    id<MTLComputePipelineState> pso = status_flag
        ? ctx->pso_crt_limb16_epilogue_lower_guarded : ctx->pso_crt_limb16_epilogue_lower;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256 || !mu_buf || !nu_buf) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_buf offset:0 atIndex:1];
    [enc setBuffer:nu_buf offset:0 atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
    if (pso == ctx->pso_crt_limb16_epilogue_lower || pso == ctx->pso_crt_limb16_epilogue_lower_guarded) {
        [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
        if (out_nf_tracked) *out_nf_tracked = true;
    }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.N, (NSUInteger)p.M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

bool ozaki::gemm::encode_crt_epilogue_upper_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    const PanelBuffers &w, id<MTLBuffer> c_buf, size_t c_offset,
    const ozaki_mtl_crt_params_t &p, const ozaki_mtl_crt_epilogue_t &ep,
    id<MTLBuffer> mu_buf, id<MTLBuffer> nu_buf,
    id<MTLBuffer> status_flag, bool *out_nf_tracked) {
    if (out_nf_tracked) *out_nf_tracked = false;
    if (!mu_buf || !nu_buf) return false;
    const int s_idx = const_crt_slot_index(p.s);
    const bool can_const_vec4 = (ep.c_col_stride == 1u) &&
                                (p.M > 0) && (p.M == p.N) && (p.N >= 4) && ((p.N & 3) == 0) &&
                                (s_idx >= 0) && is_std_const_crt_limbs(p.s, p.M_nlimbs) &&
                                (standard_moduli_tag(p.s, p.m) == (uint32_t)p.s);
    const bool pow2_ep = (ep.alpha_kind == OZAKI_ALPHA_ONE || ep.alpha_kind == OZAKI_ALPHA_POW2) &&
                         (ep.beta_kind <= 2);
    id<MTLComputePipelineState> pso_v4 = can_const_vec4
        ? ctx->crt(pow2_ep ? CrtKernel::UpperPowerOfTwo : CrtKernel::UpperGeneral, s_idx, status_flag != nil)
        : nil;
    if (can_const_vec4 && pso_v4 && pso_v4.maxTotalThreadsPerThreadgroup >= 128) {
        ozaki_mtl_crt_epilogue_t ep_local = ep;
        ep_local.pad0 = ((ep.c_row_stride & 1u) == 0u && (c_offset & 15u) == 0u) ? 1 : 0;
        const NSUInteger T = ((NSUInteger)p.N + 127u) / 128u;
        const NSUInteger num_tri = (T * (T + 1u)) >> 1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pso_v4];
        [enc setBuffer:w.c_rem offset:0 atIndex:0];
        [enc setBuffer:mu_buf offset:0 atIndex:1];
        [enc setBuffer:nu_buf offset:0 atIndex:2];
        [enc setBuffer:c_buf offset:c_offset atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBytes:&ep_local length:sizeof(ep_local) atIndex:5];
        if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
        if (pow2_ep) {
            [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
            if (out_nf_tracked) *out_nf_tracked = true;
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_tri, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        return true;
    }
    id<MTLComputePipelineState> pso = status_flag
        ? ctx->pso_crt_limb16_epilogue_upper_guarded : ctx->pso_crt_limb16_epilogue_upper;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:w.c_rem offset:0 atIndex:0];
    [enc setBuffer:mu_buf offset:0 atIndex:1];
    [enc setBuffer:nu_buf offset:0 atIndex:2];
    [enc setBuffer:c_buf offset:c_offset atIndex:3];
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc setBytes:&ep length:sizeof(ep) atIndex:5];
    if (status_flag) [enc setBuffer:status_flag offset:0 atIndex:6];
    if (pso == ctx->pso_crt_limb16_epilogue_upper || pso == ctx->pso_crt_limb16_epilogue_upper_guarded) {
        [enc setBuffer:ctx->buf_crt_out_nonfinite offset:0 atIndex:(status_flag ? 7 : 6)];
        if (out_nf_tracked) *out_nf_tracked = true;
    }
    [enc dispatchThreads:MTLSizeMake((NSUInteger)p.N, (NSUInteger)p.M, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

bool ozaki::gemm::encode_check_finite_matrix_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    id<MTLBuffer> c_buf, size_t c_offset, int M, int N, uint32_t tri_mode,
    const ozaki_mtl_crt_epilogue_t &ep, id<MTLBuffer> status_flag) {
    if (!ctx || !cb || !c_buf || !status_flag || M <= 0 || N <= 0) {
        return false;
    }
    const uint32_t dims[4] = {(uint32_t)M, (uint32_t)N, tri_mode, 0u};
    if (tri_mode == 0u && ep.c_col_stride == 1u &&
        ctx->pso_check_finite_vec4 &&
        ctx->pso_check_finite_vec4.maxTotalThreadsPerThreadgroup >= 128) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:ctx->pso_check_finite_vec4];
        [enc setBuffer:c_buf offset:c_offset atIndex:0];
        [enc setBuffer:status_flag offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(((NSUInteger)N + 127u) / 128u,
                                              ((NSUInteger)M + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        return true;
    }
    if (tri_mode == 2u && ep.c_col_stride == 1u && M == N &&
        ctx->pso_check_finite_upper_vec4 &&
        ctx->pso_check_finite_upper_vec4.maxTotalThreadsPerThreadgroup >= 128) {
        const NSUInteger T = ((NSUInteger)N + 127u) / 128u;
        const NSUInteger num_tri = (T * (T + 1u)) >> 1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:ctx->pso_check_finite_upper_vec4];
        [enc setBuffer:c_buf offset:c_offset atIndex:0];
        [enc setBuffer:status_flag offset:0 atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tri, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc endEncoding];
        return true;
    }
    if (!ctx->pso_check_finite_lower ||
        ctx->pso_check_finite_lower.maxTotalThreadsPerThreadgroup < 256) {
        return false;
    }
    const bool rows_across = (ep.c_col_stride > ep.c_row_stride);
    const MTLSize grid = rows_across ? MTLSizeMake((NSUInteger)M, (NSUInteger)N, 1)
                                     : MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:ctx->pso_check_finite_lower];
    [enc setBuffer:c_buf offset:c_offset atIndex:0];
    [enc setBuffer:status_flag offset:0 atIndex:1];
    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    [enc endEncoding];
    return true;
}

bool ozaki::gemm::encode_operand_gpu(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    bool is_a, int rows, int cols, int rows_pad, int cols_pad, int s,
    id<MTLBuffer> input, size_t input_offset,
    uint32_t vec_stride, uint32_t elem_stride,
    id<MTLBuffer> shifts, size_t shifts_offset, id<MTLBuffer> output,
    id<MTLBuffer> status_flag) {
    (void)is_a;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    const bool ok = dispatch_operand_strided_enc(
        ctx, enc, rows, cols, rows_pad, cols_pad, s,
        input, input_offset, vec_stride, elem_stride, shifts, shifts_offset, output, status_flag);
    [enc endEncoding];
    return ok;
}

bool ozaki::gemm::encode_fused_scale_direct_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso, NSUInteger tg_threads,
    id<MTLBuffer> vals, size_t vals_offset,
    id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, id<MTLBuffer> status_flag,
    const ozaki_mtl_fused_se_params_t &fp, uint32_t tg_rows) {
    if (!ctx || !enc || !pso || pso.maxTotalThreadsPerThreadgroup < tg_threads ||
        !vals || !shifts_out || !scan_out || !out_planes || !status_flag || tg_rows == 0u) {
        return false;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:vals_offset atIndex:0];
    [enc setBuffer:shifts_out offset:0 atIndex:1];
    [enc setBuffer:scan_out offset:0 atIndex:2];
    [enc setBuffer:out_planes offset:0 atIndex:3];
    [enc setBuffer:ctx->buf_moduli offset:0 atIndex:4];
    [enc setBuffer:status_flag offset:0 atIndex:5];
    [enc setBytes:&fp length:sizeof(fp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tg_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return true;
}

bool ozaki::gemm::encode_fused_scale_direct_cb(
    const ozaki_metal_ctx_t *ctx, id<MTLCommandBuffer> cb,
    id<MTLBuffer> vals, size_t vals_offset,
    id<MTLBuffer> shifts_out, id<MTLBuffer> scan_out,
    id<MTLBuffer> out_planes, id<MTLBuffer> status_flag,
    const ozaki_mtl_fused_se_params_t &fp, uint32_t tg_rows,
    bool use_128) {
    if (!ctx || !cb) return false;
    id<MTLComputePipelineState> pso = use_128
        ? ctx->pso_fused_scale_encode_direct_128 : ctx->pso_fused_scale_encode_direct;
    const NSUInteger tg_threads = use_128 ? 128 : 256;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < tg_threads) return false;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!enc) return false;
    const bool ok = encode_fused_scale_direct_enc(
        ctx, enc, pso, tg_threads, vals, vals_offset, shifts_out, scan_out,
        out_planes, status_flag, fp, tg_rows);
    [enc endEncoding];
    return ok;
}

bool ozaki::gemm::encode_trans_vec4_128_kchunk_enc(
    const ozaki_metal_ctx_t *ctx, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> vals, id<MTLBuffer> shifts, id<MTLBuffer> out_planes,
    const ozaki_mtl_encode_kchunk_params_t &kp, NSUInteger grid_x) {
    if (!ctx || !enc || !vals || !shifts || !out_planes || grid_x == 0) {
        return false;
    }
    id<MTLComputePipelineState> pso = ctx->pso_encode_trans_vec4_128_kchunk;
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:vals offset:0 atIndex:0];
    [enc setBuffer:shifts offset:0 atIndex:1];
    [enc setBuffer:out_planes offset:0 atIndex:2];
    [enc setBuffer:ctx->buf_moduli offset:0 atIndex:3];
    [enc setBytes:&kp length:sizeof(kp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, ((NSUInteger)kp.rows_pad + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    return true;
}

/* Contiguous row-strip parallel ARM64 NEON column-norm scaling for RowMajor NoTrans B
 * (or ColMajor Trans B) where rows of length N are contiguous with row stride `ldb`.
 * Runs on CPU while GPU wires and executes fused A, eliminating the GPU scale_B pass
 * with 100% linear cache-friendly streaming and exact ozaki_fast_shift_vector parity.
 * Returns 0 on finite success, 1 on non-finite element in B, -2 on scratch OOM. */
int ozaki::gemm::cpu_neon_scale_cols_rowstrip(
    int K, int N, const double *B, size_t ldb, double log2_budget,
    std::vector<double> &scratch_sum, std::vector<double> &scratch_max,
    int32_t *nu_out, uint32_t *out_fallback_vecs) {
    if (out_fallback_vecs) *out_fallback_vecs = 0u;
    if (K <= 0 || N <= 0 || !B || !nu_out) return -1;

    constexpr int kStripMaxCols = 4096;
    const int T = ozaki_cpu_limit_threads(std::min(32, K / 32));
    const int k_blk = 1 + (K - 1) / T;
    const int strip_cap = std::min(N, kStripMaxCols);
    const size_t need = (size_t)T * (size_t)strip_cap;
    if (scratch_sum.size() < need || scratch_max.size() < need) {
        try {
            scratch_sum.resize(need);
            scratch_max.resize(need);
        } catch (...) {
            return -2;
        }
    }

    const double half_budget = 0.5 * log2_budget;
    const double margin = 0x1p-44 * (double)K + 0x1p-30;
    double *const s_sum = scratch_sum.data();
    double *const s_max = scratch_max.data();

    for (int j0 = 0; j0 < N; j0 += kStripMaxCols) {
        const int jb = std::min(kStripMaxCols, N - j0);
        ozaki_cpu_dispatch_apply((size_t)T, ^(size_t tid) {
            const size_t k0 = tid * static_cast<size_t>(k_blk);
            const size_t k1 = std::min(static_cast<size_t>(K), k0 + static_cast<size_t>(k_blk));
            double *lsum = s_sum + tid * (size_t)jb;
            double *lmax = s_max + tid * (size_t)jb;
            memset(lsum, 0, (size_t)jb * sizeof(double));
            memset(lmax, 0, (size_t)jb * sizeof(double));
            if (k0 >= k1) return;
#if defined(__aarch64__)
            const int j_vec = jb & ~7;
#endif
            for (size_t k = k0; k < k1; ++k) {
                const double *row = B + k * ldb + (size_t)j0;
                int j = 0;
#if defined(__aarch64__)
                for (; j < j_vec; j += 8) {
                    float64x2_t v0 = vld1q_f64(row + j + 0);
                    float64x2_t v1 = vld1q_f64(row + j + 2);
                    float64x2_t v2 = vld1q_f64(row + j + 4);
                    float64x2_t v3 = vld1q_f64(row + j + 6);
                    vst1q_f64(lsum + j + 0, vfmaq_f64(vld1q_f64(lsum + j + 0), v0, v0));
                    vst1q_f64(lsum + j + 2, vfmaq_f64(vld1q_f64(lsum + j + 2), v1, v1));
                    vst1q_f64(lsum + j + 4, vfmaq_f64(vld1q_f64(lsum + j + 4), v2, v2));
                    vst1q_f64(lsum + j + 6, vfmaq_f64(vld1q_f64(lsum + j + 6), v3, v3));
                    vst1q_f64(lmax + j + 0, vmaxq_f64(vld1q_f64(lmax + j + 0), vabsq_f64(v0)));
                    vst1q_f64(lmax + j + 2, vmaxq_f64(vld1q_f64(lmax + j + 2), vabsq_f64(v1)));
                    vst1q_f64(lmax + j + 4, vmaxq_f64(vld1q_f64(lmax + j + 4), vabsq_f64(v2)));
                    vst1q_f64(lmax + j + 6, vmaxq_f64(vld1q_f64(lmax + j + 6), vabsq_f64(v3)));
                }
#endif
                for (; j < jb; ++j) {
                    const double v = row[j];
                    lsum[j] += v * v;
                    const double a = std::fabs(v);
                    if (std::isnan(a) || a > lmax[j]) lmax[j] = a;
                }
            }
        });

        for (int j = 0; j < jb; ++j) {
            double s2 = 0.0;
            double ma = 0.0;
            for (int t = 0; t < T; ++t) {
                s2 += s_sum[(size_t)t * (size_t)jb + (size_t)j];
                const double m = s_max[(size_t)t * (size_t)jb + (size_t)j];
                if (std::isnan(m) || m > ma) ma = m;
            }
            if (!std::isfinite(ma) || std::isnan(s2)) {
                return 1;
            }
            if (ma == 0.0) {
                nu_out[j0 + j] = 0;
                continue;
            }
            if (std::isfinite(s2) && s2 > 0x1p-900 && s2 < 0x1p+900 &&
                ma > 0x1p-450 && ma < 0x1p+450) {
                const double val = half_budget - 0.5 * std::log2(s2);
                const double lo = std::floor(val - margin);
                const double hi = std::floor(val + margin);
                if (lo == hi) {
                    nu_out[j0 + j] = (int32_t)lo;
                    continue;
                }
            }
            const double *col = B + (size_t)(j0 + j);
            for (int k = 0; k < K; ++k) {
                if (!std::isfinite(col[(size_t)k * ldb])) return 1;
            }
            nu_out[j0 + j] = ozaki_fast_shift_vector(K, col, ldb, log2_budget);
            if (out_fallback_vecs) ++(*out_fallback_vecs);
        }
    }
    return 0;
}
