/* Darwin AArch64 NEON & private-ZA FP64 SME GEMM microkernels.
 * NEON microkernels (5x8, 6x8, 4x8) live BEFORE .arch armv9.2-a+sme so they
 * cannot emit any SME instructions and run on all Apple Silicon (M1..M5+).
 * SME microkernels (8-tile 32x16 + 4-tile 16x16 tail + pure-register FMOPA
 * contention probe) are strictly isolated inside the SME arch slice below. */
#if defined(__APPLE__) && defined(__aarch64__)
.text

/* ============================================================================
 * Hand-tuned AArch64 NEON FP64 DGEMM microkernels (5x8, 6x8, 4x8)
 * ============================================================================ */

.macro neon_save_v8_v15
    stp d15, d14, [sp, #-64]!
    .cfi_def_cfa_offset 64
    .cfi_offset b15, -64
    .cfi_offset b14, -56
    stp d13, d12, [sp, #16]
    .cfi_offset b13, -48
    .cfi_offset b12, -40
    stp d11, d10, [sp, #32]
    .cfi_offset b11, -32
    .cfi_offset b10, -24
    stp d9, d8, [sp, #48]
    .cfi_offset b9, -16
    .cfi_offset b8, -8
.endm

.macro neon_restore_v8_v15
    ldp d9, d8, [sp, #48]
    .cfi_restore b9
    .cfi_restore b8
    ldp d11, d10, [sp, #32]
    .cfi_restore b11
    .cfi_restore b10
    ldp d13, d12, [sp, #16]
    .cfi_restore b13
    .cfi_restore b12
    ldp d15, d14, [sp], #64
    .cfi_def_cfa_offset 0
    .cfi_restore b15
    .cfi_restore b14
.endm

/* void ozaki_neon_f64_5x8(size_t kc, const double *a, const double *b,
 *                         double *acc, size_t acc_ld, int continuation);
 *
 * Fixed K-stride = 16 doubles (128 bytes) for both packed A and packed B.
 * Exact 20 independent accumulators (v0..v19), double-buffered B (v24..v27 / v28..v31)
 * and pipelined A loads (v20..v23). Strictly bounded reads (5 doubles A, 8 doubles B).
 */
.p2align 4
.globl _ozaki_neon_f64_5x8
.private_extern _ozaki_neon_f64_5x8
_ozaki_neon_f64_5x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #3
    cbz w5, L5x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    ldp q10, q11, [x10, #32]
    add x10, x10, x4
    ldp q12, q13, [x10]
    ldp q14, q15, [x10, #32]
    add x10, x10, x4
    ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    b L5x8_check_k
L5x8_zero:
    movi v0.2d,  #0
    movi v1.2d,  #0
    movi v2.2d,  #0
    movi v3.2d,  #0
    movi v4.2d,  #0
    movi v5.2d,  #0
    movi v6.2d,  #0
    movi v7.2d,  #0
    movi v8.2d,  #0
    movi v9.2d,  #0
    movi v10.2d, #0
    movi v11.2d, #0
    movi v12.2d, #0
    movi v13.2d, #0
    movi v14.2d, #0
    movi v15.2d, #0
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
L5x8_check_k:
    cbz x0, L5x8_store
    lsr x9, x0, #1
    cbz x9, L5x8_tail

    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]
    ldr d22,      [x1, #32]

.p2align 4
L5x8_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]

    ldp q30, q31, [x2, #160]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]

    ldr q20, [x1, #128]
    ldr d23, [x1, #160]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]

    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]

    ldr q21, [x1, #144]
    add x1, x1, #256
    add x2, x2, #256
    fmla v16.2d, v24.2d, v22.d[0]
    fmla v17.2d, v25.2d, v22.d[0]
    fmla v18.2d, v26.2d, v22.d[0]
    fmla v19.2d, v27.2d, v22.d[0]

    subs x9, x9, #1
    b.eq L5x8_drain

    ldp q24, q25, [x2]
    fmla v0.2d,  v28.2d, v20.d[0]
    fmla v1.2d,  v29.2d, v20.d[0]
    fmla v2.2d,  v30.2d, v20.d[0]
    fmla v3.2d,  v31.2d, v20.d[0]

    ldp q26, q27, [x2, #32]
    fmla v4.2d,  v28.2d, v20.d[1]
    fmla v5.2d,  v29.2d, v20.d[1]
    fmla v6.2d,  v30.2d, v20.d[1]
    fmla v7.2d,  v31.2d, v20.d[1]

    ldr q20, [x1]
    ldr d22, [x1, #32]
    fmla v8.2d,  v28.2d, v21.d[0]
    fmla v9.2d,  v29.2d, v21.d[0]
    fmla v10.2d, v30.2d, v21.d[0]
    fmla v11.2d, v31.2d, v21.d[0]

    fmla v12.2d, v28.2d, v21.d[1]
    fmla v13.2d, v29.2d, v21.d[1]
    fmla v14.2d, v30.2d, v21.d[1]
    fmla v15.2d, v31.2d, v21.d[1]

    ldr q21, [x1, #16]
    fmla v16.2d, v28.2d, v23.d[0]
    fmla v17.2d, v29.2d, v23.d[0]
    fmla v18.2d, v30.2d, v23.d[0]
    fmla v19.2d, v31.2d, v23.d[0]
    b L5x8_loop

L5x8_drain:
    fmla v0.2d,  v28.2d, v20.d[0]
    fmla v1.2d,  v29.2d, v20.d[0]
    fmla v2.2d,  v30.2d, v20.d[0]
    fmla v3.2d,  v31.2d, v20.d[0]
    fmla v4.2d,  v28.2d, v20.d[1]
    fmla v5.2d,  v29.2d, v20.d[1]
    fmla v6.2d,  v30.2d, v20.d[1]
    fmla v7.2d,  v31.2d, v20.d[1]
    fmla v8.2d,  v28.2d, v21.d[0]
    fmla v9.2d,  v29.2d, v21.d[0]
    fmla v10.2d, v30.2d, v21.d[0]
    fmla v11.2d, v31.2d, v21.d[0]
    fmla v12.2d, v28.2d, v21.d[1]
    fmla v13.2d, v29.2d, v21.d[1]
    fmla v14.2d, v30.2d, v21.d[1]
    fmla v15.2d, v31.2d, v21.d[1]
    fmla v16.2d, v28.2d, v23.d[0]
    fmla v17.2d, v29.2d, v23.d[0]
    fmla v18.2d, v30.2d, v23.d[0]
    fmla v19.2d, v31.2d, v23.d[0]
    tbz x0, #0, L5x8_store

L5x8_tail:
    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]
    ldr d22,      [x1, #32]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]
    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]
    fmla v16.2d, v24.2d, v22.d[0]
    fmla v17.2d, v25.2d, v22.d[0]
    fmla v18.2d, v26.2d, v22.d[0]
    fmla v19.2d, v27.2d, v22.d[0]

L5x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    stp q10, q11, [x10, #32]
    add x10, x10, x4
    stp q12, q13, [x10]
    stp q14, q15, [x10, #32]
    add x10, x10, x4
    stp q16, q17, [x10]
    stp q18, q19, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* void ozaki_neon_f64_6x8(size_t kc, const double *a, const double *b,
 *                         double *acc, size_t acc_ld, int continuation);
 *
 * Companion 6x8 microkernel completing 5+5+6 across each 16-row SME strip
 * with ldp/stp accumulator transfers and pipelined A preloads.
 */
.p2align 4
.globl _ozaki_neon_f64_6x8
.private_extern _ozaki_neon_f64_6x8
_ozaki_neon_f64_6x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #3
    cbz w5, L6x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    add x10, x10, x4
    ldp q20, q21, [x10]
    ldp q22, q23, [x10, #32]
    add x10, x10, x4
    ldp q24, q25, [x10]
    ldp q26, q27, [x10, #32]
    add x10, x10, x4
    ldp q28, q29, [x10]
    ldp q30, q31, [x10, #32]
    b L6x8_check_k
L6x8_zero:
    movi v0.2d,  #0
    movi v1.2d,  #0
    movi v2.2d,  #0
    movi v3.2d,  #0
    movi v4.2d,  #0
    movi v5.2d,  #0
    movi v6.2d,  #0
    movi v7.2d,  #0
    movi v16.2d, #0
    movi v17.2d, #0
    movi v18.2d, #0
    movi v19.2d, #0
    movi v20.2d, #0
    movi v21.2d, #0
    movi v22.2d, #0
    movi v23.2d, #0
    movi v24.2d, #0
    movi v25.2d, #0
    movi v26.2d, #0
    movi v27.2d, #0
    movi v28.2d, #0
    movi v29.2d, #0
    movi v30.2d, #0
    movi v31.2d, #0
L6x8_check_k:
    cbz x0, L6x8_store
    lsr x9, x0, #1
    cbz x9, L6x8_tail

.p2align 4
L6x8_loop:
    ldp q8,  q9,  [x1]
    ldr q10,      [x1, #32]
    ldp q12, q13, [x2]
    ldp q14, q15, [x2, #32]
    fmla v0.2d,  v12.2d, v8.d[0]
    fmla v1.2d,  v13.2d, v8.d[0]
    fmla v2.2d,  v14.2d, v8.d[0]
    fmla v3.2d,  v15.2d, v8.d[0]
    fmla v4.2d,  v12.2d, v8.d[1]
    fmla v5.2d,  v13.2d, v8.d[1]
    fmla v6.2d,  v14.2d, v8.d[1]
    fmla v7.2d,  v15.2d, v8.d[1]
    ldr q11,      [x1, #128]
    fmla v16.2d, v12.2d, v9.d[0]
    fmla v17.2d, v13.2d, v9.d[0]
    fmla v18.2d, v14.2d, v9.d[0]
    fmla v19.2d, v15.2d, v9.d[0]
    fmla v20.2d, v12.2d, v9.d[1]
    fmla v21.2d, v13.2d, v9.d[1]
    fmla v22.2d, v14.2d, v9.d[1]
    fmla v23.2d, v15.2d, v9.d[1]
    ldr q8,       [x1, #144]
    fmla v24.2d, v12.2d, v10.d[0]
    fmla v25.2d, v13.2d, v10.d[0]
    fmla v26.2d, v14.2d, v10.d[0]
    fmla v27.2d, v15.2d, v10.d[0]
    ldr q9,       [x1, #160]
    fmla v28.2d, v12.2d, v10.d[1]
    fmla v29.2d, v13.2d, v10.d[1]
    fmla v30.2d, v14.2d, v10.d[1]
    fmla v31.2d, v15.2d, v10.d[1]

    ldp q12, q13, [x2, #128]
    ldp q14, q15, [x2, #160]
    add x1, x1, #256
    add x2, x2, #256
    fmla v0.2d,  v12.2d, v11.d[0]
    fmla v1.2d,  v13.2d, v11.d[0]
    fmla v2.2d,  v14.2d, v11.d[0]
    fmla v3.2d,  v15.2d, v11.d[0]
    fmla v4.2d,  v12.2d, v11.d[1]
    fmla v5.2d,  v13.2d, v11.d[1]
    fmla v6.2d,  v14.2d, v11.d[1]
    fmla v7.2d,  v15.2d, v11.d[1]
    fmla v16.2d, v12.2d, v8.d[0]
    fmla v17.2d, v13.2d, v8.d[0]
    fmla v18.2d, v14.2d, v8.d[0]
    fmla v19.2d, v15.2d, v8.d[0]
    fmla v20.2d, v12.2d, v8.d[1]
    fmla v21.2d, v13.2d, v8.d[1]
    fmla v22.2d, v14.2d, v8.d[1]
    fmla v23.2d, v15.2d, v8.d[1]
    fmla v24.2d, v12.2d, v9.d[0]
    fmla v25.2d, v13.2d, v9.d[0]
    fmla v26.2d, v14.2d, v9.d[0]
    fmla v27.2d, v15.2d, v9.d[0]
    fmla v28.2d, v12.2d, v9.d[1]
    fmla v29.2d, v13.2d, v9.d[1]
    fmla v30.2d, v14.2d, v9.d[1]
    fmla v31.2d, v15.2d, v9.d[1]
    subs x9, x9, #1
    b.ne L6x8_loop
    tbz x0, #0, L6x8_store

L6x8_tail:
    ldp q8,  q9,  [x1]
    ldr q10,      [x1, #32]
    ldp q12, q13, [x2]
    ldp q14, q15, [x2, #32]
    fmla v0.2d,  v12.2d, v8.d[0]
    fmla v1.2d,  v13.2d, v8.d[0]
    fmla v2.2d,  v14.2d, v8.d[0]
    fmla v3.2d,  v15.2d, v8.d[0]
    fmla v4.2d,  v12.2d, v8.d[1]
    fmla v5.2d,  v13.2d, v8.d[1]
    fmla v6.2d,  v14.2d, v8.d[1]
    fmla v7.2d,  v15.2d, v8.d[1]
    fmla v16.2d, v12.2d, v9.d[0]
    fmla v17.2d, v13.2d, v9.d[0]
    fmla v18.2d, v14.2d, v9.d[0]
    fmla v19.2d, v15.2d, v9.d[0]
    fmla v20.2d, v12.2d, v9.d[1]
    fmla v21.2d, v13.2d, v9.d[1]
    fmla v22.2d, v14.2d, v9.d[1]
    fmla v23.2d, v15.2d, v9.d[1]
    fmla v24.2d, v12.2d, v10.d[0]
    fmla v25.2d, v13.2d, v10.d[0]
    fmla v26.2d, v14.2d, v10.d[0]
    fmla v27.2d, v15.2d, v10.d[0]
    fmla v28.2d, v12.2d, v10.d[1]
    fmla v29.2d, v13.2d, v10.d[1]
    fmla v30.2d, v14.2d, v10.d[1]
    fmla v31.2d, v15.2d, v10.d[1]

L6x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q16, q17, [x10]
    stp q18, q19, [x10, #32]
    add x10, x10, x4
    stp q20, q21, [x10]
    stp q22, q23, [x10, #32]
    add x10, x10, x4
    stp q24, q25, [x10]
    stp q26, q27, [x10, #32]
    add x10, x10, x4
    stp q28, q29, [x10]
    stp q30, q31, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* void ozaki_neon_f64_4x8(size_t kc, const double *a, const double *b,
 *                         double *acc, size_t acc_ld, int continuation);
 *
 * 16 independent accumulators (v0..v15) with full double-buffered ldp loads for
 * both A (v20..v21 / v22..v23) and B (v24..v27 / v28..v31). Used for partial edge rows.
 */
.p2align 4
.globl _ozaki_neon_f64_4x8
.private_extern _ozaki_neon_f64_4x8
_ozaki_neon_f64_4x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #3
    cbz w5, L4x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    ldp q10, q11, [x10, #32]
    add x10, x10, x4
    ldp q12, q13, [x10]
    ldp q14, q15, [x10, #32]
    b L4x8_check_k
L4x8_zero:
    movi v0.2d,  #0
    movi v1.2d,  #0
    movi v2.2d,  #0
    movi v3.2d,  #0
    movi v4.2d,  #0
    movi v5.2d,  #0
    movi v6.2d,  #0
    movi v7.2d,  #0
    movi v8.2d,  #0
    movi v9.2d,  #0
    movi v10.2d, #0
    movi v11.2d, #0
    movi v12.2d, #0
    movi v13.2d, #0
    movi v14.2d, #0
    movi v15.2d, #0
L4x8_check_k:
    cbz x0, L4x8_store
    lsr x9, x0, #1
    cbz x9, L4x8_tail

    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]

.p2align 4
L4x8_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]

    ldp q30, q31, [x2, #160]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]

    ldp q22, q23, [x1, #128]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]

    add x1, x1, #256
    add x2, x2, #256
    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]

    subs x9, x9, #1
    b.eq L4x8_drain

    ldp q24, q25, [x2]
    fmla v0.2d,  v28.2d, v22.d[0]
    fmla v1.2d,  v29.2d, v22.d[0]
    fmla v2.2d,  v30.2d, v22.d[0]
    fmla v3.2d,  v31.2d, v22.d[0]

    ldp q26, q27, [x2, #32]
    fmla v4.2d,  v28.2d, v22.d[1]
    fmla v5.2d,  v29.2d, v22.d[1]
    fmla v6.2d,  v30.2d, v22.d[1]
    fmla v7.2d,  v31.2d, v22.d[1]

    ldp q20, q21, [x1]
    fmla v8.2d,  v28.2d, v23.d[0]
    fmla v9.2d,  v29.2d, v23.d[0]
    fmla v10.2d, v30.2d, v23.d[0]
    fmla v11.2d, v31.2d, v23.d[0]

    fmla v12.2d, v28.2d, v23.d[1]
    fmla v13.2d, v29.2d, v23.d[1]
    fmla v14.2d, v30.2d, v23.d[1]
    fmla v15.2d, v31.2d, v23.d[1]
    b L4x8_loop

L4x8_drain:
    fmla v0.2d,  v28.2d, v22.d[0]
    fmla v1.2d,  v29.2d, v22.d[0]
    fmla v2.2d,  v30.2d, v22.d[0]
    fmla v3.2d,  v31.2d, v22.d[0]
    fmla v4.2d,  v28.2d, v22.d[1]
    fmla v5.2d,  v29.2d, v22.d[1]
    fmla v6.2d,  v30.2d, v22.d[1]
    fmla v7.2d,  v31.2d, v22.d[1]
    fmla v8.2d,  v28.2d, v23.d[0]
    fmla v9.2d,  v29.2d, v23.d[0]
    fmla v10.2d, v30.2d, v23.d[0]
    fmla v11.2d, v31.2d, v23.d[0]
    fmla v12.2d, v28.2d, v23.d[1]
    fmla v13.2d, v29.2d, v23.d[1]
    fmla v14.2d, v30.2d, v23.d[1]
    fmla v15.2d, v31.2d, v23.d[1]
    tbz x0, #0, L4x8_store

L4x8_tail:
    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldp q20, q21, [x1]
    fmla v0.2d,  v24.2d, v20.d[0]
    fmla v1.2d,  v25.2d, v20.d[0]
    fmla v2.2d,  v26.2d, v20.d[0]
    fmla v3.2d,  v27.2d, v20.d[0]
    fmla v4.2d,  v24.2d, v20.d[1]
    fmla v5.2d,  v25.2d, v20.d[1]
    fmla v6.2d,  v26.2d, v20.d[1]
    fmla v7.2d,  v27.2d, v20.d[1]
    fmla v8.2d,  v24.2d, v21.d[0]
    fmla v9.2d,  v25.2d, v21.d[0]
    fmla v10.2d, v26.2d, v21.d[0]
    fmla v11.2d, v27.2d, v21.d[0]
    fmla v12.2d, v24.2d, v21.d[1]
    fmla v13.2d, v25.2d, v21.d[1]
    fmla v14.2d, v26.2d, v21.d[1]
    fmla v15.2d, v27.2d, v21.d[1]

L4x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    stp q10, q11, [x10, #32]
    add x10, x10, x4
    stp q12, q13, [x10]
    stp q14, q15, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* ============================================================================
 * Hand-tuned AArch64 NEON FP32 SGEMM microkernels (5x16, 4x16, 8x8)
 *
 * Fixed K-stride = 32 floats (128 bytes = 1 cache line) for packed A and B.
 * 5x16 uses exact 20 vector accumulators (v0..v19, Apple M5 Pro k_acc=20 peak
 * plateau) with full double-buffered A and B loads; 4x16 (16 accs) pairs cleanly
 * to tile 32-row strips as 5+5+5+5+4+4+4 with zero 24-acc M-core drop.
 * 8x8 (16 accs) accelerates nr=8..15 partial column edges.
 * ============================================================================ */

/* void ozaki_neon_f32_5x16(size_t kc, const float *a, const float *b,
 *                          float *acc, size_t acc_ld, int continuation);
 * Strictly bounded reads: 5 floats A (20B), 16 floats B (64B). */
.p2align 4
.globl _ozaki_neon_f32_5x16
.private_extern _ozaki_neon_f32_5x16
_ozaki_neon_f32_5x16:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #2
    cbz w5, Lf32_5x16_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    ldp q10, q11, [x10, #32]
    add x10, x10, x4
    ldp q12, q13, [x10]
    ldp q14, q15, [x10, #32]
    add x10, x10, x4
    ldp q16, q17, [x10]
    ldp q18, q19, [x10, #32]
    b Lf32_5x16_check_k
Lf32_5x16_zero:
    movi v0.4s,  #0
    movi v1.4s,  #0
    movi v2.4s,  #0
    movi v3.4s,  #0
    movi v4.4s,  #0
    movi v5.4s,  #0
    movi v6.4s,  #0
    movi v7.4s,  #0
    movi v8.4s,  #0
    movi v9.4s,  #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
Lf32_5x16_check_k:
    cbz x0, Lf32_5x16_store
    lsr x9, x0, #1
    cbz x9, Lf32_5x16_tail

    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldr q20,      [x1]
    ldr s21,      [x1, #16]

.p2align 4
Lf32_5x16_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.4s,  v24.4s, v20.s[0]
    fmla v1.4s,  v25.4s, v20.s[0]
    fmla v2.4s,  v26.4s, v20.s[0]
    fmla v3.4s,  v27.4s, v20.s[0]

    ldp q30, q31, [x2, #160]
    fmla v4.4s,  v24.4s, v20.s[1]
    fmla v5.4s,  v25.4s, v20.s[1]
    fmla v6.4s,  v26.4s, v20.s[1]
    fmla v7.4s,  v27.4s, v20.s[1]

    ldr q22,      [x1, #128]
    ldr s23,      [x1, #144]
    fmla v8.4s,  v24.4s, v20.s[2]
    fmla v9.4s,  v25.4s, v20.s[2]
    fmla v10.4s, v26.4s, v20.s[2]
    fmla v11.4s, v27.4s, v20.s[2]

    fmla v12.4s, v24.4s, v20.s[3]
    fmla v13.4s, v25.4s, v20.s[3]
    fmla v14.4s, v26.4s, v20.s[3]
    fmla v15.4s, v27.4s, v20.s[3]

    add x1, x1, #256
    add x2, x2, #256
    fmla v16.4s, v24.4s, v21.s[0]
    fmla v17.4s, v25.4s, v21.s[0]
    fmla v18.4s, v26.4s, v21.s[0]
    fmla v19.4s, v27.4s, v21.s[0]

    subs x9, x9, #1
    b.eq Lf32_5x16_drain

    ldp q24, q25, [x2]
    fmla v0.4s,  v28.4s, v22.s[0]
    fmla v1.4s,  v29.4s, v22.s[0]
    fmla v2.4s,  v30.4s, v22.s[0]
    fmla v3.4s,  v31.4s, v22.s[0]

    ldp q26, q27, [x2, #32]
    fmla v4.4s,  v28.4s, v22.s[1]
    fmla v5.4s,  v29.4s, v22.s[1]
    fmla v6.4s,  v30.4s, v22.s[1]
    fmla v7.4s,  v31.4s, v22.s[1]

    ldr q20,      [x1]
    ldr s21,      [x1, #16]
    fmla v8.4s,  v28.4s, v22.s[2]
    fmla v9.4s,  v29.4s, v22.s[2]
    fmla v10.4s, v30.4s, v22.s[2]
    fmla v11.4s, v31.4s, v22.s[2]

    fmla v12.4s, v28.4s, v22.s[3]
    fmla v13.4s, v29.4s, v22.s[3]
    fmla v14.4s, v30.4s, v22.s[3]
    fmla v15.4s, v31.4s, v22.s[3]

    fmla v16.4s, v28.4s, v23.s[0]
    fmla v17.4s, v29.4s, v23.s[0]
    fmla v18.4s, v30.4s, v23.s[0]
    fmla v19.4s, v31.4s, v23.s[0]
    b Lf32_5x16_loop

Lf32_5x16_drain:
    fmla v0.4s,  v28.4s, v22.s[0]
    fmla v1.4s,  v29.4s, v22.s[0]
    fmla v2.4s,  v30.4s, v22.s[0]
    fmla v3.4s,  v31.4s, v22.s[0]
    fmla v4.4s,  v28.4s, v22.s[1]
    fmla v5.4s,  v29.4s, v22.s[1]
    fmla v6.4s,  v30.4s, v22.s[1]
    fmla v7.4s,  v31.4s, v22.s[1]
    fmla v8.4s,  v28.4s, v22.s[2]
    fmla v9.4s,  v29.4s, v22.s[2]
    fmla v10.4s, v30.4s, v22.s[2]
    fmla v11.4s, v31.4s, v22.s[2]
    fmla v12.4s, v28.4s, v22.s[3]
    fmla v13.4s, v29.4s, v22.s[3]
    fmla v14.4s, v30.4s, v22.s[3]
    fmla v15.4s, v31.4s, v22.s[3]
    fmla v16.4s, v28.4s, v23.s[0]
    fmla v17.4s, v29.4s, v23.s[0]
    fmla v18.4s, v30.4s, v23.s[0]
    fmla v19.4s, v31.4s, v23.s[0]
    tbz x0, #0, Lf32_5x16_store

Lf32_5x16_tail:
    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldr q20,      [x1]
    ldr s21,      [x1, #16]
    fmla v0.4s,  v24.4s, v20.s[0]
    fmla v1.4s,  v25.4s, v20.s[0]
    fmla v2.4s,  v26.4s, v20.s[0]
    fmla v3.4s,  v27.4s, v20.s[0]
    fmla v4.4s,  v24.4s, v20.s[1]
    fmla v5.4s,  v25.4s, v20.s[1]
    fmla v6.4s,  v26.4s, v20.s[1]
    fmla v7.4s,  v27.4s, v20.s[1]
    fmla v8.4s,  v24.4s, v20.s[2]
    fmla v9.4s,  v25.4s, v20.s[2]
    fmla v10.4s, v26.4s, v20.s[2]
    fmla v11.4s, v27.4s, v20.s[2]
    fmla v12.4s, v24.4s, v20.s[3]
    fmla v13.4s, v25.4s, v20.s[3]
    fmla v14.4s, v26.4s, v20.s[3]
    fmla v15.4s, v27.4s, v20.s[3]
    fmla v16.4s, v24.4s, v21.s[0]
    fmla v17.4s, v25.4s, v21.s[0]
    fmla v18.4s, v26.4s, v21.s[0]
    fmla v19.4s, v27.4s, v21.s[0]

Lf32_5x16_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    stp q10, q11, [x10, #32]
    add x10, x10, x4
    stp q12, q13, [x10]
    stp q14, q15, [x10, #32]
    add x10, x10, x4
    stp q16, q17, [x10]
    stp q18, q19, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* void ozaki_neon_f32_4x16(size_t kc, const float *a, const float *b,
 *                          float *acc, size_t acc_ld, int continuation);
 * 16 accumulators (v0..v15), double-buffered A (v20/v22) and B (v24..v27/v28..v31).
 * Strictly bounded reads: 4 floats A (16B), 16 floats B (64B). */
.p2align 4
.globl _ozaki_neon_f32_4x16
.private_extern _ozaki_neon_f32_4x16
_ozaki_neon_f32_4x16:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #2
    cbz w5, Lf32_4x16_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    ldp q2,  q3,  [x10, #32]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    ldp q6,  q7,  [x10, #32]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    ldp q10, q11, [x10, #32]
    add x10, x10, x4
    ldp q12, q13, [x10]
    ldp q14, q15, [x10, #32]
    b Lf32_4x16_check_k
Lf32_4x16_zero:
    movi v0.4s,  #0
    movi v1.4s,  #0
    movi v2.4s,  #0
    movi v3.4s,  #0
    movi v4.4s,  #0
    movi v5.4s,  #0
    movi v6.4s,  #0
    movi v7.4s,  #0
    movi v8.4s,  #0
    movi v9.4s,  #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
Lf32_4x16_check_k:
    cbz x0, Lf32_4x16_store
    lsr x9, x0, #1
    cbz x9, Lf32_4x16_tail

    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldr q20,      [x1]

.p2align 4
Lf32_4x16_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.4s,  v24.4s, v20.s[0]
    fmla v1.4s,  v25.4s, v20.s[0]
    fmla v2.4s,  v26.4s, v20.s[0]
    fmla v3.4s,  v27.4s, v20.s[0]

    ldp q30, q31, [x2, #160]
    fmla v4.4s,  v24.4s, v20.s[1]
    fmla v5.4s,  v25.4s, v20.s[1]
    fmla v6.4s,  v26.4s, v20.s[1]
    fmla v7.4s,  v27.4s, v20.s[1]

    ldr q22,      [x1, #128]
    fmla v8.4s,  v24.4s, v20.s[2]
    fmla v9.4s,  v25.4s, v20.s[2]
    fmla v10.4s, v26.4s, v20.s[2]
    fmla v11.4s, v27.4s, v20.s[2]

    add x1, x1, #256
    add x2, x2, #256
    fmla v12.4s, v24.4s, v20.s[3]
    fmla v13.4s, v25.4s, v20.s[3]
    fmla v14.4s, v26.4s, v20.s[3]
    fmla v15.4s, v27.4s, v20.s[3]

    subs x9, x9, #1
    b.eq Lf32_4x16_drain

    ldp q24, q25, [x2]
    fmla v0.4s,  v28.4s, v22.s[0]
    fmla v1.4s,  v29.4s, v22.s[0]
    fmla v2.4s,  v30.4s, v22.s[0]
    fmla v3.4s,  v31.4s, v22.s[0]

    ldp q26, q27, [x2, #32]
    fmla v4.4s,  v28.4s, v22.s[1]
    fmla v5.4s,  v29.4s, v22.s[1]
    fmla v6.4s,  v30.4s, v22.s[1]
    fmla v7.4s,  v31.4s, v22.s[1]

    ldr q20,      [x1]
    fmla v8.4s,  v28.4s, v22.s[2]
    fmla v9.4s,  v29.4s, v22.s[2]
    fmla v10.4s, v30.4s, v22.s[2]
    fmla v11.4s, v31.4s, v22.s[2]

    fmla v12.4s, v28.4s, v22.s[3]
    fmla v13.4s, v29.4s, v22.s[3]
    fmla v14.4s, v30.4s, v22.s[3]
    fmla v15.4s, v31.4s, v22.s[3]
    b Lf32_4x16_loop

Lf32_4x16_drain:
    fmla v0.4s,  v28.4s, v22.s[0]
    fmla v1.4s,  v29.4s, v22.s[0]
    fmla v2.4s,  v30.4s, v22.s[0]
    fmla v3.4s,  v31.4s, v22.s[0]
    fmla v4.4s,  v28.4s, v22.s[1]
    fmla v5.4s,  v29.4s, v22.s[1]
    fmla v6.4s,  v30.4s, v22.s[1]
    fmla v7.4s,  v31.4s, v22.s[1]
    fmla v8.4s,  v28.4s, v22.s[2]
    fmla v9.4s,  v29.4s, v22.s[2]
    fmla v10.4s, v30.4s, v22.s[2]
    fmla v11.4s, v31.4s, v22.s[2]
    fmla v12.4s, v28.4s, v22.s[3]
    fmla v13.4s, v29.4s, v22.s[3]
    fmla v14.4s, v30.4s, v22.s[3]
    fmla v15.4s, v31.4s, v22.s[3]
    tbz x0, #0, Lf32_4x16_store

Lf32_4x16_tail:
    ldp q24, q25, [x2]
    ldp q26, q27, [x2, #32]
    ldr q20,      [x1]
    fmla v0.4s,  v24.4s, v20.s[0]
    fmla v1.4s,  v25.4s, v20.s[0]
    fmla v2.4s,  v26.4s, v20.s[0]
    fmla v3.4s,  v27.4s, v20.s[0]
    fmla v4.4s,  v24.4s, v20.s[1]
    fmla v5.4s,  v25.4s, v20.s[1]
    fmla v6.4s,  v26.4s, v20.s[1]
    fmla v7.4s,  v27.4s, v20.s[1]
    fmla v8.4s,  v24.4s, v20.s[2]
    fmla v9.4s,  v25.4s, v20.s[2]
    fmla v10.4s, v26.4s, v20.s[2]
    fmla v11.4s, v27.4s, v20.s[2]
    fmla v12.4s, v24.4s, v20.s[3]
    fmla v13.4s, v25.4s, v20.s[3]
    fmla v14.4s, v26.4s, v20.s[3]
    fmla v15.4s, v27.4s, v20.s[3]

Lf32_4x16_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    stp q2,  q3,  [x10, #32]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    stp q6,  q7,  [x10, #32]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    stp q10, q11, [x10, #32]
    add x10, x10, x4
    stp q12, q13, [x10]
    stp q14, q15, [x10, #32]
    neon_restore_v8_v15
    ret
    .cfi_endproc

/* void ozaki_neon_f32_8x8(size_t kc, const float *a, const float *b,
 *                         float *acc, size_t acc_ld, int continuation);
 * 16 accumulators (v0..v15), double-buffered A (v20..v21/v22..v23) and B (v24..v25/v28..v29).
 * Strictly bounded reads: 8 floats A (32B), 8 floats B (32B). */
.p2align 4
.globl _ozaki_neon_f32_8x8
.private_extern _ozaki_neon_f32_8x8
_ozaki_neon_f32_8x8:
    .cfi_startproc
    neon_save_v8_v15
    lsl x4, x4, #2
    cbz w5, Lf32_8x8_zero
    mov x10, x3
    ldp q0,  q1,  [x10]
    add x10, x10, x4
    ldp q2,  q3,  [x10]
    add x10, x10, x4
    ldp q4,  q5,  [x10]
    add x10, x10, x4
    ldp q6,  q7,  [x10]
    add x10, x10, x4
    ldp q8,  q9,  [x10]
    add x10, x10, x4
    ldp q10, q11, [x10]
    add x10, x10, x4
    ldp q12, q13, [x10]
    add x10, x10, x4
    ldp q14, q15, [x10]
    b Lf32_8x8_check_k
Lf32_8x8_zero:
    movi v0.4s,  #0
    movi v1.4s,  #0
    movi v2.4s,  #0
    movi v3.4s,  #0
    movi v4.4s,  #0
    movi v5.4s,  #0
    movi v6.4s,  #0
    movi v7.4s,  #0
    movi v8.4s,  #0
    movi v9.4s,  #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0
Lf32_8x8_check_k:
    cbz x0, Lf32_8x8_store
    lsr x9, x0, #1
    cbz x9, Lf32_8x8_tail

    ldp q24, q25, [x2]
    ldp q20, q21, [x1]

.p2align 4
Lf32_8x8_loop:
    ldp q28, q29, [x2, #128]
    fmla v0.4s,  v24.4s, v20.s[0]
    fmla v1.4s,  v25.4s, v20.s[0]
    fmla v2.4s,  v24.4s, v20.s[1]
    fmla v3.4s,  v25.4s, v20.s[1]

    ldp q22, q23, [x1, #128]
    fmla v4.4s,  v24.4s, v20.s[2]
    fmla v5.4s,  v25.4s, v20.s[2]
    fmla v6.4s,  v24.4s, v20.s[3]
    fmla v7.4s,  v25.4s, v20.s[3]

    fmla v8.4s,  v24.4s, v21.s[0]
    fmla v9.4s,  v25.4s, v21.s[0]
    fmla v10.4s, v24.4s, v21.s[1]
    fmla v11.4s, v25.4s, v21.s[1]

    add x1, x1, #256
    add x2, x2, #256
    fmla v12.4s, v24.4s, v21.s[2]
    fmla v13.4s, v25.4s, v21.s[2]
    fmla v14.4s, v24.4s, v21.s[3]
    fmla v15.4s, v25.4s, v21.s[3]

    subs x9, x9, #1
    b.eq Lf32_8x8_drain

    ldp q24, q25, [x2]
    fmla v0.4s,  v28.4s, v22.s[0]
    fmla v1.4s,  v29.4s, v22.s[0]
    fmla v2.4s,  v28.4s, v22.s[1]
    fmla v3.4s,  v29.4s, v22.s[1]

    ldp q20, q21, [x1]
    fmla v4.4s,  v28.4s, v22.s[2]
    fmla v5.4s,  v29.4s, v22.s[2]
    fmla v6.4s,  v28.4s, v22.s[3]
    fmla v7.4s,  v29.4s, v22.s[3]

    fmla v8.4s,  v28.4s, v23.s[0]
    fmla v9.4s,  v29.4s, v23.s[0]
    fmla v10.4s, v28.4s, v23.s[1]
    fmla v11.4s, v29.4s, v23.s[1]

    fmla v12.4s, v28.4s, v23.s[2]
    fmla v13.4s, v29.4s, v23.s[2]
    fmla v14.4s, v28.4s, v23.s[3]
    fmla v15.4s, v29.4s, v23.s[3]
    b Lf32_8x8_loop

Lf32_8x8_drain:
    fmla v0.4s,  v28.4s, v22.s[0]
    fmla v1.4s,  v29.4s, v22.s[0]
    fmla v2.4s,  v28.4s, v22.s[1]
    fmla v3.4s,  v29.4s, v22.s[1]
    fmla v4.4s,  v28.4s, v22.s[2]
    fmla v5.4s,  v29.4s, v22.s[2]
    fmla v6.4s,  v28.4s, v22.s[3]
    fmla v7.4s,  v29.4s, v22.s[3]
    fmla v8.4s,  v28.4s, v23.s[0]
    fmla v9.4s,  v29.4s, v23.s[0]
    fmla v10.4s, v28.4s, v23.s[1]
    fmla v11.4s, v29.4s, v23.s[1]
    fmla v12.4s, v28.4s, v23.s[2]
    fmla v13.4s, v29.4s, v23.s[2]
    fmla v14.4s, v28.4s, v23.s[3]
    fmla v15.4s, v29.4s, v23.s[3]
    tbz x0, #0, Lf32_8x8_store

Lf32_8x8_tail:
    ldp q24, q25, [x2]
    ldp q20, q21, [x1]
    fmla v0.4s,  v24.4s, v20.s[0]
    fmla v1.4s,  v25.4s, v20.s[0]
    fmla v2.4s,  v24.4s, v20.s[1]
    fmla v3.4s,  v25.4s, v20.s[1]
    fmla v4.4s,  v24.4s, v20.s[2]
    fmla v5.4s,  v25.4s, v20.s[2]
    fmla v6.4s,  v24.4s, v20.s[3]
    fmla v7.4s,  v25.4s, v20.s[3]
    fmla v8.4s,  v24.4s, v21.s[0]
    fmla v9.4s,  v25.4s, v21.s[0]
    fmla v10.4s, v24.4s, v21.s[1]
    fmla v11.4s, v25.4s, v21.s[1]
    fmla v12.4s, v24.4s, v21.s[2]
    fmla v13.4s, v25.4s, v21.s[2]
    fmla v14.4s, v24.4s, v21.s[3]
    fmla v15.4s, v25.4s, v21.s[3]

Lf32_8x8_store:
    mov x10, x3
    stp q0,  q1,  [x10]
    add x10, x10, x4
    stp q2,  q3,  [x10]
    add x10, x10, x4
    stp q4,  q5,  [x10]
    add x10, x10, x4
    stp q6,  q7,  [x10]
    add x10, x10, x4
    stp q8,  q9,  [x10]
    add x10, x10, x4
    stp q10, q11, [x10]
    add x10, x10, x4
    stp q12, q13, [x10]
    add x10, x10, x4
    stp q14, q15, [x10]
    neon_restore_v8_v15
    ret
    .cfi_endproc

#ifdef OZAKI_SME_ABI_TEST
.macro neon_probe_abi symbol, target
.p2align 4
.globl \symbol
.private_extern \symbol
\symbol:
    .cfi_startproc
    stp x29, x30, [sp, #-80]!
    .cfi_def_cfa_offset 80
    .cfi_offset x29, -80
    .cfi_offset x30, -72
    stp d15, d14, [sp, #16]
    .cfi_offset b15, -64
    .cfi_offset b14, -56
    stp d13, d12, [sp, #32]
    .cfi_offset b13, -48
    .cfi_offset b12, -40
    stp d11, d10, [sp, #48]
    .cfi_offset b11, -32
    .cfi_offset b10, -24
    stp d9, d8, [sp, #64]
    .cfi_offset b9, -16
    .cfi_offset b8, -8
    mov x9, #0x5678
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov \reg, x9
    add x9, x9, #1
.endr
    bl \target
    mov w0, #1
    mov x9, #0x5678
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov x10, \reg
    cmp x10, x9
    b.ne Lneon_probe_done\@
    add x9, x9, #1
.endr
    mov w0, #0
Lneon_probe_done\@:
    ldp d9, d8, [sp, #64]
    .cfi_restore b9
    .cfi_restore b8
    ldp d11, d10, [sp, #48]
    .cfi_restore b11
    .cfi_restore b10
    ldp d13, d12, [sp, #32]
    .cfi_restore b13
    .cfi_restore b12
    ldp d15, d14, [sp, #16]
    .cfi_restore b15
    .cfi_restore b14
    ldp x29, x30, [sp], #80
    .cfi_def_cfa_offset 0
    .cfi_restore x29
    .cfi_restore x30
    ret
    .cfi_endproc
.endm

neon_probe_abi _ozaki_neon_f64_test_5x8_abi, _ozaki_neon_f64_5x8
neon_probe_abi _ozaki_neon_f64_test_6x8_abi, _ozaki_neon_f64_6x8
neon_probe_abi _ozaki_neon_f64_test_4x8_abi, _ozaki_neon_f64_4x8
neon_probe_abi _ozaki_neon_f32_test_5x16_abi, _ozaki_neon_f32_5x16
neon_probe_abi _ozaki_neon_f32_test_4x16_abi, _ozaki_neon_f32_4x16
neon_probe_abi _ozaki_neon_f32_test_8x8_abi, _ozaki_neon_f32_8x8
#endif

/* ============================================================================
 * Darwin AArch64 private-ZA FP64 SME GEMM microkernels (8-tile 32x16 + 4-tile 16x16)
 * ============================================================================ */
.arch armv9.2-a+sme+sme-f64f64

.p2align 2
.globl _ozaki_sme_f64_svl
.private_extern _ozaki_sme_f64_svl
_ozaki_sme_f64_svl:
    rdsvl x0, #1
    ret

/* Entering or leaving streaming mode clears the SIMD registers. Preserve the
 * low 64 bits of D8-D15 and use Darwin's frame record for the lazy-save call. */
.macro sme_save_frame
    stp d15, d14, [sp, #-80]!
    .cfi_def_cfa_offset 80
    .cfi_offset b15, -80
    .cfi_offset b14, -72
    stp d13, d12, [sp, #16]
    .cfi_offset b13, -64
    .cfi_offset b12, -56
    stp d11, d10, [sp, #32]
    .cfi_offset b11, -48
    .cfi_offset b10, -40
    stp d9, d8, [sp, #48]
    .cfi_offset b9, -32
    .cfi_offset b8, -24
    stp x29, x30, [sp, #64]
    .cfi_offset w29, -16
    .cfi_offset w30, -8
    add x29, sp, #64
    .cfi_def_cfa w29, 16
.endm

.macro sme_restore_frame
    ldp d9, d8, [sp, #48]
    .cfi_restore b9
    .cfi_restore b8
    ldp d11, d10, [sp, #32]
    .cfi_restore b11
    .cfi_restore b10
    ldp d13, d12, [sp, #16]
    .cfi_restore b13
    .cfi_restore b12
    ldp d15, d14, [sp]
    .cfi_restore b15
    .cfi_restore b14
    ldp x29, x30, [sp, #64]
    .cfi_def_cfa wsp, 80
    .cfi_restore w29
    .cfi_restore w30
    add sp, sp, #80
    .cfi_def_cfa_offset 0
    ret
.endm

.macro sme_commit_lazy_save
    mrs x16, TPIDR2_EL0
    cbz x16, Lza_ready\@
    /* The AAPCS64 support routine preserves the kernel arguments in X0-X7. */
    bl ___arm_tpidr2_save
    msr TPIDR2_EL0, xzr
Lza_ready\@:
.endm

/* Transfer 16x16 (za0..za3) horizontal slices to/from row-major scratch at X11,
 * row stride X6 bytes, X17 = 8 (offset 8 doubles = 64 bytes). */
.macro transfer_accumulator_4t op, pred
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lacc4_row\@:
    \op {za0h.d[w12, 0]}, \pred, [x13]
    \op {za1h.d[w12, 0]}, \pred, [x13, x17, lsl #3]
    \op {za2h.d[w12, 0]}, \pred, [x14]
    \op {za3h.d[w12, 0]}, \pred, [x14, x17, lsl #3]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lacc4_row\@
.endm

/* Transfer 32x16 (za0..za7) horizontal slices to/from row-major scratch at X11,
 * row stride X6 bytes, X17 = 8. */
.macro transfer_accumulator_8t op, pred
    mov x13, x11
    add x14, x11, x6, lsl #3
    add x15, x14, x6, lsl #3
    add x16, x15, x6, lsl #3
    mov w12, #0
Lacc8_row\@:
    \op {za0h.d[w12, 0]}, \pred, [x13]
    \op {za1h.d[w12, 0]}, \pred, [x13, x17, lsl #3]
    \op {za2h.d[w12, 0]}, \pred, [x14]
    \op {za3h.d[w12, 0]}, \pred, [x14, x17, lsl #3]
    \op {za4h.d[w12, 0]}, \pred, [x15]
    \op {za5h.d[w12, 0]}, \pred, [x15, x17, lsl #3]
    \op {za6h.d[w12, 0]}, \pred, [x16]
    \op {za7h.d[w12, 0]}, \pred, [x16, x17, lsl #3]
    add x13, x13, x6
    add x14, x14, x6
    add x15, x15, x6
    add x16, x16, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lacc8_row\@
.endm

/* Accumulate 16x16 into za0..za3 with unroll-by-2 software pipelining.
 * Inputs: X0 = kc, \areg = pack_a strip, \breg = pack_b strip.
 * Clobbers: X13, X14, X15, Z0-Z7. Preserves Z30, Z31, P0, X17. */
.macro accumulate_group_4t areg, breg
    cbz x0, Lacc4_done\@
    mov x13, \areg
    mov x14, \breg
    lsr x15, x0, #1
    cbz x15, Lacc4_tail\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x14]
    ld1d {z3.d}, p0/z, [x14, #1, mul vl]
Lacc4_loop\@:
    ld1d {z4.d}, p0/z, [x13, #2, mul vl]
    ld1d {z5.d}, p0/z, [x13, #3, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z3.d
    ld1d {z6.d}, p0/z, [x14, #2, mul vl]
    ld1d {z7.d}, p0/z, [x14, #3, mul vl]
    fmopa za2.d, p0/m, p0/m, z1.d, z2.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
    add x13, x13, #256
    add x14, x14, #256
    subs x15, x15, #1
    b.eq Lacc4_drain\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z4.d, z6.d
    fmopa za1.d, p0/m, p0/m, z4.d, z7.d
    ld1d {z2.d}, p0/z, [x14]
    ld1d {z3.d}, p0/z, [x14, #1, mul vl]
    fmopa za2.d, p0/m, p0/m, z5.d, z6.d
    fmopa za3.d, p0/m, p0/m, z5.d, z7.d
    b Lacc4_loop\@
Lacc4_drain\@:
    fmopa za0.d, p0/m, p0/m, z4.d, z6.d
    fmopa za1.d, p0/m, p0/m, z4.d, z7.d
    fmopa za2.d, p0/m, p0/m, z5.d, z6.d
    fmopa za3.d, p0/m, p0/m, z5.d, z7.d
    tbz x0, #0, Lacc4_done\@
Lacc4_tail\@:
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x14]
    ld1d {z3.d}, p0/z, [x14, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z3.d
    fmopa za2.d, p0/m, p0/m, z1.d, z2.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
Lacc4_done\@:
.endm

/* Accumulate 32x16 into all 8 FP64 tiles za0..za7 (6 loads per 8 FMOPAs = 0.75 ld/FMOPA)
 * with unroll-by-2 software pipelining.
 * Inputs: X0 = kc, \a0reg = strip 0 (rows 0..15), \a1reg = strip 1 (rows 16..31), \breg = B strip.
 * Clobbers: X13, X14, X15, X16, Z0-Z11. Preserves Z30, Z31, P0, X17. */
.macro accumulate_group_8t a0reg, a1reg, breg
    cbz x0, Lacc8_done\@
    mov x13, \a0reg
    mov x16, \a1reg
    mov x14, \breg
    lsr x15, x0, #1
    cbz x15, Lacc8_tail\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x16]
    ld1d {z3.d}, p0/z, [x16, #1, mul vl]
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
Lacc8_loop\@:
    ld1d {z6.d}, p0/z, [x13, #2, mul vl]
    ld1d {z7.d}, p0/z, [x13, #3, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    ld1d {z8.d}, p0/z, [x16, #2, mul vl]
    ld1d {z9.d}, p0/z, [x16, #3, mul vl]
    fmopa za2.d, p0/m, p0/m, z1.d, z4.d
    fmopa za3.d, p0/m, p0/m, z1.d, z5.d
    ld1d {z10.d}, p0/z, [x14, #2, mul vl]
    ld1d {z11.d}, p0/z, [x14, #3, mul vl]
    fmopa za4.d, p0/m, p0/m, z2.d, z4.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    add x13, x13, #256
    add x16, x16, #256
    add x14, x14, #256
    fmopa za6.d, p0/m, p0/m, z3.d, z4.d
    fmopa za7.d, p0/m, p0/m, z3.d, z5.d
    subs x15, x15, #1
    b.eq Lacc8_drain\@
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z6.d, z10.d
    fmopa za1.d, p0/m, p0/m, z6.d, z11.d
    ld1d {z2.d}, p0/z, [x16]
    ld1d {z3.d}, p0/z, [x16, #1, mul vl]
    fmopa za2.d, p0/m, p0/m, z7.d, z10.d
    fmopa za3.d, p0/m, p0/m, z7.d, z11.d
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
    fmopa za4.d, p0/m, p0/m, z8.d, z10.d
    fmopa za5.d, p0/m, p0/m, z8.d, z11.d
    fmopa za6.d, p0/m, p0/m, z9.d, z10.d
    fmopa za7.d, p0/m, p0/m, z9.d, z11.d
    b Lacc8_loop\@
Lacc8_drain\@:
    fmopa za0.d, p0/m, p0/m, z6.d, z10.d
    fmopa za1.d, p0/m, p0/m, z6.d, z11.d
    fmopa za2.d, p0/m, p0/m, z7.d, z10.d
    fmopa za3.d, p0/m, p0/m, z7.d, z11.d
    fmopa za4.d, p0/m, p0/m, z8.d, z10.d
    fmopa za5.d, p0/m, p0/m, z8.d, z11.d
    fmopa za6.d, p0/m, p0/m, z9.d, z10.d
    fmopa za7.d, p0/m, p0/m, z9.d, z11.d
    tbz x0, #0, Lacc8_done\@
Lacc8_tail\@:
    ld1d {z0.d}, p0/z, [x13]
    ld1d {z1.d}, p0/z, [x13, #1, mul vl]
    ld1d {z2.d}, p0/z, [x16]
    ld1d {z3.d}, p0/z, [x16, #1, mul vl]
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z1.d, z4.d
    fmopa za3.d, p0/m, p0/m, z1.d, z5.d
    fmopa za4.d, p0/m, p0/m, z2.d, z4.d
    fmopa za5.d, p0/m, p0/m, z2.d, z5.d
    fmopa za6.d, p0/m, p0/m, z3.d, z4.d
    fmopa za7.d, p0/m, p0/m, z3.d, z5.d
Lacc8_done\@:
.endm

#ifdef OZAKI_SME_ABI_TEST
.macro single_tile_wrapper symbol, target
    .p2align 2
    .globl \symbol
    .private_extern \symbol
\symbol:
    mov x6, x4
    mov w7, w5
    mov x4, #1
    mov x5, #1
    b \target
.endm
#endif

/* void ozaki_sme_f64_macro(size_t kc, const double *pack_a,
 *     const double *pack_b, double *accumulator, size_t a_groups,
 *     size_t b_groups, size_t acc_ld, int continuation);
 *
 * Uses 8-tile 32x16 blocks for pairs of A groups and 4-tile 16x16 for any odd tail.
 */
.p2align 4
.globl _ozaki_sme_f64_macro
.private_extern _ozaki_sme_f64_macro
_ozaki_sme_f64_macro:
    .cfi_startproc
    cbz x4, Lgemm_return
    cbz x5, Lgemm_return
    cbnz x0, Lgemm_enter
    cbz w7, Lgemm_enter
Lgemm_return:
    ret
Lgemm_enter:
    sme_save_frame
    sme_commit_lazy_save
    lsl x6, x6, #3
    lsl x8, x0, #7                   // Group stride: kc * 16 doubles in bytes.
    smstart
    ptrue p0.d
    mov x17, #8
Lgemm_b_group:
    mov x9, x1                       // Current A group strip 0.
    mov x10, x4                      // Remaining A groups.
    mov x11, x3                      // Current accumulator tile (row-major).
Lgemm_a_pair:
    cmp x10, #2
    b.lo Lgemm_a_tail
    cbz w7, Lgemm_zero8
    transfer_accumulator_8t ld1d, p0/z
    b Lgemm_begin_k8
Lgemm_zero8:
    zero {za}
    cbz x0, Lgemm_store8
Lgemm_begin_k8:
    add x12, x9, x8
    accumulate_group_8t x9, x12, x2
Lgemm_store8:
    transfer_accumulator_8t st1d, p0
    add x9, x9, x8, lsl #1
    add x11, x11, x6, lsl #5         // Advance 32 accumulator rows.
    sub x10, x10, #2
    b Lgemm_a_pair
Lgemm_a_tail:
    cbz x10, Lgemm_b_next
    cbz w7, Lgemm_zero4
    transfer_accumulator_4t ld1d, p0/z
    b Lgemm_begin_k4
Lgemm_zero4:
    zero {za}
    cbz x0, Lgemm_store4
Lgemm_begin_k4:
    accumulate_group_4t x9, x2
Lgemm_store4:
    transfer_accumulator_4t st1d, p0
Lgemm_b_next:
    add x2, x2, x8                   // Next B group.
    add x3, x3, #128                 // Advance 16 accumulator columns.
    subs x5, x5, #1
    b.ne Lgemm_b_group
    smstop
    sme_restore_frame
    .cfi_endproc

/* Direct column-major store for 16x16 (za0..za3), alpha in Z30, beta in Z31. */
.macro store_column_quad beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lstore_cols4\@:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za2v.d[w12, 0]
    mova z2.d, p0/m, za1v.d[w12, 0]
    mova z3.d, p0/m, za3v.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x14]
    ld1d {z19.d}, p0/z, [x14, #1, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x14]
    st1d {z3.d}, p0, [x14, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_cols4\@
.endm

/* Direct column-major store for 32x16 (za0..za7), alpha in Z30, beta in Z31. */
.macro store_column_oct beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lstore_cols8\@:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za2v.d[w12, 0]
    mova z2.d, p0/m, za4v.d[w12, 0]
    mova z3.d, p0/m, za6v.d[w12, 0]
    mova z4.d, p0/m, za1v.d[w12, 0]
    mova z5.d, p0/m, za3v.d[w12, 0]
    mova z6.d, p0/m, za5v.d[w12, 0]
    mova z7.d, p0/m, za7v.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
    fmul z4.d, z30.d, z4.d
    fmul z5.d, z30.d, z5.d
    fmul z6.d, z30.d, z6.d
    fmul z7.d, z30.d, z7.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x13, #2, mul vl]
    ld1d {z19.d}, p0/z, [x13, #3, mul vl]
    ld1d {z20.d}, p0/z, [x14]
    ld1d {z21.d}, p0/z, [x14, #1, mul vl]
    ld1d {z22.d}, p0/z, [x14, #2, mul vl]
    ld1d {z23.d}, p0/z, [x14, #3, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
    fmul z20.d, z31.d, z20.d
    fmul z21.d, z31.d, z21.d
    fmul z22.d, z31.d, z22.d
    fmul z23.d, z31.d, z23.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
    fadd z4.d, z4.d, z20.d
    fadd z5.d, z5.d, z21.d
    fadd z6.d, z6.d, z22.d
    fadd z7.d, z7.d, z23.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x13, #2, mul vl]
    st1d {z3.d}, p0, [x13, #3, mul vl]
    st1d {z4.d}, p0, [x14]
    st1d {z5.d}, p0, [x14, #1, mul vl]
    st1d {z6.d}, p0, [x14, #2, mul vl]
    st1d {z7.d}, p0, [x14, #3, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_cols8\@
.endm

.p2align 4
.globl _ozaki_sme_f64_colmajor
.private_extern _ozaki_sme_f64_colmajor
_ozaki_sme_f64_colmajor:
    .cfi_startproc
    cbz x4, Lcol_return
    cbz x5, Lcol_return
    cbnz x0, Lcol_enter
    cmp w7, #1
    b.ne Lcol_enter
Lcol_return:
    ret
Lcol_enter:
    sme_save_frame
    sub sp, sp, #16
    stp d0, d1, [sp]
    sme_commit_lazy_save
    ldp x16, x17, [sp]
    add sp, sp, #16
    lsl x6, x6, #3
    lsl x8, x0, #7
    smstart
    ptrue p0.d
    dup z30.d, x16
    dup z31.d, x17
Lcol_b_group:
    mov x9, x1
    mov x10, x4
    mov x11, x3
Lcol_a_pair:
    cmp x10, #2
    b.lo Lcol_a_tail
    zero {za}
    add x12, x9, x8
    accumulate_group_8t x9, x12, x2

    cbz w7, Lcol_store8_beta0
    cmp w7, #1
    b.eq Lcol_store8_beta1
    store_column_oct 2
    b Lcol_pair_adv
Lcol_store8_beta0:
    store_column_oct 0
    b Lcol_pair_adv
Lcol_store8_beta1:
    store_column_oct 1
Lcol_pair_adv:
    add x9, x9, x8, lsl #1
    add x11, x11, #256
    sub x10, x10, #2
    b Lcol_a_pair
Lcol_a_tail:
    cbz x10, Lcol_b_next
    zero {za}
    accumulate_group_4t x9, x2

    cbz w7, Lcol_store4_beta0
    cmp w7, #1
    b.eq Lcol_store4_beta1
    store_column_quad 2
    b Lcol_b_next
Lcol_store4_beta0:
    store_column_quad 0
    b Lcol_b_next
Lcol_store4_beta1:
    store_column_quad 1
Lcol_b_next:
    add x2, x2, x8
    add x3, x3, x6, lsl #4
    subs x5, x5, #1
    b.ne Lcol_b_group
    smstop
    sme_restore_frame
    .cfi_endproc

/* Direct row-major store for 16x16 (za0..za3), alpha in Z30, beta in Z31. */
.macro store_row_quad beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    mov w12, #0
Lstore_rows4\@:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x14]
    ld1d {z19.d}, p0/z, [x14, #1, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x14]
    st1d {z3.d}, p0, [x14, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_rows4\@
.endm

/* Direct row-major store for 32x16 (za0..za7), alpha in Z30, beta in Z31. */
.macro store_row_oct beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #3
    add x15, x14, x6, lsl #3
    add x16, x15, x6, lsl #3
    mov w12, #0
Lstore_rows8\@:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    mova z4.d, p0/m, za4h.d[w12, 0]
    mova z5.d, p0/m, za5h.d[w12, 0]
    mova z6.d, p0/m, za6h.d[w12, 0]
    mova z7.d, p0/m, za7h.d[w12, 0]
    fmul z0.d, z30.d, z0.d
    fmul z1.d, z30.d, z1.d
    fmul z2.d, z30.d, z2.d
    fmul z3.d, z30.d, z3.d
    fmul z4.d, z30.d, z4.d
    fmul z5.d, z30.d, z5.d
    fmul z6.d, z30.d, z6.d
    fmul z7.d, z30.d, z7.d
.if \beta_mode != 0
    ld1d {z16.d}, p0/z, [x13]
    ld1d {z17.d}, p0/z, [x13, #1, mul vl]
    ld1d {z18.d}, p0/z, [x14]
    ld1d {z19.d}, p0/z, [x14, #1, mul vl]
    ld1d {z20.d}, p0/z, [x15]
    ld1d {z21.d}, p0/z, [x15, #1, mul vl]
    ld1d {z22.d}, p0/z, [x16]
    ld1d {z23.d}, p0/z, [x16, #1, mul vl]
.if \beta_mode == 2
    fmul z16.d, z31.d, z16.d
    fmul z17.d, z31.d, z17.d
    fmul z18.d, z31.d, z18.d
    fmul z19.d, z31.d, z19.d
    fmul z20.d, z31.d, z20.d
    fmul z21.d, z31.d, z21.d
    fmul z22.d, z31.d, z22.d
    fmul z23.d, z31.d, z23.d
.endif
    fadd z0.d, z0.d, z16.d
    fadd z1.d, z1.d, z17.d
    fadd z2.d, z2.d, z18.d
    fadd z3.d, z3.d, z19.d
    fadd z4.d, z4.d, z20.d
    fadd z5.d, z5.d, z21.d
    fadd z6.d, z6.d, z22.d
    fadd z7.d, z7.d, z23.d
.endif
    st1d {z0.d}, p0, [x13]
    st1d {z1.d}, p0, [x13, #1, mul vl]
    st1d {z2.d}, p0, [x14]
    st1d {z3.d}, p0, [x14, #1, mul vl]
    st1d {z4.d}, p0, [x15]
    st1d {z5.d}, p0, [x15, #1, mul vl]
    st1d {z6.d}, p0, [x16]
    st1d {z7.d}, p0, [x16, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add x15, x15, x6
    add x16, x16, x6
    add w12, w12, #1
    cmp w12, #8
    b.lo Lstore_rows8\@
.endm

.p2align 4
.globl _ozaki_sme_f64_rowmajor
.private_extern _ozaki_sme_f64_rowmajor
_ozaki_sme_f64_rowmajor:
    .cfi_startproc
    cbz x4, Lrow_return
    cbz x5, Lrow_return
    cbnz x0, Lrow_enter
    cmp w7, #1
    b.ne Lrow_enter
Lrow_return:
    ret
Lrow_enter:
    sme_save_frame
    sub sp, sp, #16
    stp d0, d1, [sp]
    sme_commit_lazy_save
    ldp x16, x17, [sp]
    add sp, sp, #16
    lsl x6, x6, #3
    lsl x8, x0, #7
    smstart
    ptrue p0.d
    dup z30.d, x16
    dup z31.d, x17
Lrow_a_pair:
    cmp x4, #2
    b.lo Lrow_a_tail
    mov x9, x2                       // Current B group.
    mov x10, x5                      // Remaining B groups.
    mov x11, x3                      // Current C tile (row-major).
Lrow_b_oct:
    zero {za}
    add x12, x1, x8
    accumulate_group_8t x1, x12, x9

    cbz w7, Lrow_store8_beta0
    cmp w7, #1
    b.eq Lrow_store8_beta1
    store_row_oct 2
    b Lrow_b_oct_adv
Lrow_store8_beta0:
    store_row_oct 0
    b Lrow_b_oct_adv
Lrow_store8_beta1:
    store_row_oct 1
Lrow_b_oct_adv:
    add x9, x9, x8
    add x11, x11, #128
    subs x10, x10, #1
    b.ne Lrow_b_oct
    add x1, x1, x8, lsl #1
    add x3, x3, x6, lsl #5
    sub x4, x4, #2
    b Lrow_a_pair
Lrow_a_tail:
    cbz x4, Lrow_done
    mov x9, x2
    mov x10, x5
    mov x11, x3
Lrow_b_quad:
    zero {za}
    accumulate_group_4t x1, x9

    cbz w7, Lrow_store4_beta0
    cmp w7, #1
    b.eq Lrow_store4_beta1
    store_row_quad 2
    b Lrow_b_quad_adv
Lrow_store4_beta0:
    store_row_quad 0
    b Lrow_b_quad_adv
Lrow_store4_beta1:
    store_row_quad 1
Lrow_b_quad_adv:
    add x9, x9, x8
    add x11, x11, #128
    subs x10, x10, #1
    b.ne Lrow_b_quad
Lrow_done:
    smstop
    sme_restore_frame
    .cfi_endproc

/* ============================================================================
 * Darwin AArch64 private-ZA FP32 SME GEMM microkernels (4-tile 32x32)
 *
 * SVL = 64B = 16 floats -> 4 FP32 ZA tiles (za0.s..za3.s) form one 32x32 block.
 * Packed strip width = 32 floats (128 bytes = 2 SVL) per K-step; group stride
 * = kc * 128 bytes (x8 = kc << 7). Unroll-by-2 software pipelining hides the
 * 4-cycle FMOPA latency across za0..za3 at 1.0 ld/FMOPA (512 FLOPs/cycle/SME).
 * ============================================================================ */

/* Transfer 32x32 (za0.s..za3.s) horizontal slices to/from row-major scratch at X11,
 * row stride X6 bytes, X17 = 16 (offset 16 floats = 64 bytes). */
.macro transfer_accumulator_f32_4t op, pred
    mov x13, x11
    add x14, x11, x6, lsl #4
    mov w12, #0
Lacc_f32_row\@:
    \op {za0h.s[w12, 0]}, \pred, [x13]
    \op {za1h.s[w12, 0]}, \pred, [x13, x17, lsl #2]
    \op {za2h.s[w12, 0]}, \pred, [x14]
    \op {za3h.s[w12, 0]}, \pred, [x14, x17, lsl #2]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #16
    b.lo Lacc_f32_row\@
.endm

/* Accumulate 32x32 into za0.s..za3.s with unroll-by-2 software pipelining.
 * Inputs: X0 = kc, \areg = pack_a 32-float strip, \breg = pack_b 32-float strip.
 * Clobbers: X13, X14, X15, Z0-Z7. Preserves Z30, Z31, P0, X17. */
.macro accumulate_group_f32_4t areg, breg
    cbz x0, Lacc_f32_done\@
    mov x13, \areg
    mov x14, \breg
    lsr x15, x0, #1
    cbz x15, Lacc_f32_tail\@
    ld1w {z0.s}, p0/z, [x13]
    ld1w {z1.s}, p0/z, [x13, #1, mul vl]
    ld1w {z2.s}, p0/z, [x14]
    ld1w {z3.s}, p0/z, [x14, #1, mul vl]
Lacc_f32_loop\@:
    ld1w {z4.s}, p0/z, [x13, #2, mul vl]
    ld1w {z5.s}, p0/z, [x13, #3, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa za1.s, p0/m, p0/m, z0.s, z3.s
    ld1w {z6.s}, p0/z, [x14, #2, mul vl]
    ld1w {z7.s}, p0/z, [x14, #3, mul vl]
    fmopa za2.s, p0/m, p0/m, z1.s, z2.s
    fmopa za3.s, p0/m, p0/m, z1.s, z3.s
    add x13, x13, #256
    add x14, x14, #256
    subs x15, x15, #1
    b.eq Lacc_f32_drain\@
    ld1w {z0.s}, p0/z, [x13]
    ld1w {z1.s}, p0/z, [x13, #1, mul vl]
    fmopa za0.s, p0/m, p0/m, z4.s, z6.s
    fmopa za1.s, p0/m, p0/m, z4.s, z7.s
    ld1w {z2.s}, p0/z, [x14]
    ld1w {z3.s}, p0/z, [x14, #1, mul vl]
    fmopa za2.s, p0/m, p0/m, z5.s, z6.s
    fmopa za3.s, p0/m, p0/m, z5.s, z7.s
    b Lacc_f32_loop\@
Lacc_f32_drain\@:
    fmopa za0.s, p0/m, p0/m, z4.s, z6.s
    fmopa za1.s, p0/m, p0/m, z4.s, z7.s
    fmopa za2.s, p0/m, p0/m, z5.s, z6.s
    fmopa za3.s, p0/m, p0/m, z5.s, z7.s
    tbz x0, #0, Lacc_f32_done\@
Lacc_f32_tail\@:
    ld1w {z0.s}, p0/z, [x13]
    ld1w {z1.s}, p0/z, [x13, #1, mul vl]
    ld1w {z2.s}, p0/z, [x14]
    ld1w {z3.s}, p0/z, [x14, #1, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa za1.s, p0/m, p0/m, z0.s, z3.s
    fmopa za2.s, p0/m, p0/m, z1.s, z2.s
    fmopa za3.s, p0/m, p0/m, z1.s, z3.s
Lacc_f32_done\@:
.endm

/* void ozaki_sme_f32_macro(size_t kc, const float *pack_a,
 *     const float *pack_b, float *accumulator, size_t a_groups,
 *     size_t b_groups, size_t acc_ld, int continuation); */
.p2align 4
.globl _ozaki_sme_f32_macro
.private_extern _ozaki_sme_f32_macro
_ozaki_sme_f32_macro:
    .cfi_startproc
    cbz x4, Lsgemm_return
    cbz x5, Lsgemm_return
    cbnz x0, Lsgemm_enter
    cbz w7, Lsgemm_enter
Lsgemm_return:
    ret
Lsgemm_enter:
    sme_save_frame
    sme_commit_lazy_save
    lsl x6, x6, #2                   // Row stride in bytes (acc_ld * 4).
    lsl x8, x0, #7                   // Group stride: kc * 32 floats in bytes.
    smstart
    ptrue p0.s
    mov x17, #16
Lsgemm_b_group:
    mov x9, x1                       // Current A group strip (32 rows).
    mov x10, x4                      // Remaining A groups.
    mov x11, x3                      // Current accumulator tile (row-major).
Lsgemm_a_group:
    cbz w7, Lsgemm_zero4
    transfer_accumulator_f32_4t ld1w, p0/z
    b Lsgemm_begin_k4
Lsgemm_zero4:
    zero {za}
    cbz x0, Lsgemm_store4
Lsgemm_begin_k4:
    accumulate_group_f32_4t x9, x2
Lsgemm_store4:
    transfer_accumulator_f32_4t st1w, p0
    add x9, x9, x8
    add x11, x11, x6, lsl #5         // Advance 32 accumulator rows.
    subs x10, x10, #1
    b.ne Lsgemm_a_group
    add x2, x2, x8                   // Next B group (32 cols).
    add x3, x3, #128                 // Advance 32 accumulator columns.
    subs x5, x5, #1
    b.ne Lsgemm_b_group
    smstop
    sme_restore_frame
    .cfi_endproc

/* Direct column-major store for 32x32 (za0.s..za3.s), alpha in Z30.s, beta in Z31.s. */
.macro store_column_f32_4t beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #4         // Advance 16 columns.
    mov w12, #0
Lstore_f32_cols4\@:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za2v.s[w12, 0]
    mova z2.s, p0/m, za1v.s[w12, 0]
    mova z3.s, p0/m, za3v.s[w12, 0]
    fmul z0.s, z30.s, z0.s
    fmul z1.s, z30.s, z1.s
    fmul z2.s, z30.s, z2.s
    fmul z3.s, z30.s, z3.s
.if \beta_mode != 0
    ld1w {z16.s}, p0/z, [x13]
    ld1w {z17.s}, p0/z, [x13, #1, mul vl]
    ld1w {z18.s}, p0/z, [x14]
    ld1w {z19.s}, p0/z, [x14, #1, mul vl]
.if \beta_mode == 2
    fmul z16.s, z31.s, z16.s
    fmul z17.s, z31.s, z17.s
    fmul z18.s, z31.s, z18.s
    fmul z19.s, z31.s, z19.s
.endif
    fadd z0.s, z0.s, z16.s
    fadd z1.s, z1.s, z17.s
    fadd z2.s, z2.s, z18.s
    fadd z3.s, z3.s, z19.s
.endif
    st1w {z0.s}, p0, [x13]
    st1w {z1.s}, p0, [x13, #1, mul vl]
    st1w {z2.s}, p0, [x14]
    st1w {z3.s}, p0, [x14, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #16
    b.lo Lstore_f32_cols4\@
.endm

/* void ozaki_sme_f32_colmajor(size_t kc, const float *pack_a, const float *pack_b,
 *     float *c, size_t a_groups, size_t b_groups, size_t ldc, int beta_mode,
 *     float alpha, float beta); */
.p2align 4
.globl _ozaki_sme_f32_colmajor
.private_extern _ozaki_sme_f32_colmajor
_ozaki_sme_f32_colmajor:
    .cfi_startproc
    cbz x4, Lscol_return
    cbz x5, Lscol_return
    cbnz x0, Lscol_enter
    cmp w7, #1
    b.ne Lscol_enter
Lscol_return:
    ret
Lscol_enter:
    sme_save_frame
    sub sp, sp, #16
    stp s0, s1, [sp]
    sme_commit_lazy_save
    ldp w16, w17, [sp]
    add sp, sp, #16
    lsl x6, x6, #2                   // Column stride in bytes (ldc * 4).
    lsl x8, x0, #7                   // Group stride: kc * 32 floats in bytes.
    smstart
    ptrue p0.s
    dup z30.s, w16
    dup z31.s, w17
Lscol_b_group:
    mov x9, x1
    mov x10, x4
    mov x11, x3
Lscol_a_group:
    zero {za}
    accumulate_group_f32_4t x9, x2

    cbz w7, Lscol_store4_beta0
    cmp w7, #1
    b.eq Lscol_store4_beta1
    store_column_f32_4t 2
    b Lscol_a_adv
Lscol_store4_beta0:
    store_column_f32_4t 0
    b Lscol_a_adv
Lscol_store4_beta1:
    store_column_f32_4t 1
Lscol_a_adv:
    add x9, x9, x8
    add x11, x11, #128               // Advance 32 rows down the column.
    subs x10, x10, #1
    b.ne Lscol_a_group
    add x2, x2, x8
    add x3, x3, x6, lsl #5           // Advance 32 columns.
    subs x5, x5, #1
    b.ne Lscol_b_group
    smstop
    sme_restore_frame
    .cfi_endproc

/* Direct row-major store for 32x32 (za0.s..za3.s), alpha in Z30.s, beta in Z31.s. */
.macro store_row_f32_4t beta_mode
    mov x13, x11
    add x14, x11, x6, lsl #4         // Advance 16 rows.
    mov w12, #0
Lstore_f32_rows4\@:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    mova z2.s, p0/m, za2h.s[w12, 0]
    mova z3.s, p0/m, za3h.s[w12, 0]
    fmul z0.s, z30.s, z0.s
    fmul z1.s, z30.s, z1.s
    fmul z2.s, z30.s, z2.s
    fmul z3.s, z30.s, z3.s
.if \beta_mode != 0
    ld1w {z16.s}, p0/z, [x13]
    ld1w {z17.s}, p0/z, [x13, #1, mul vl]
    ld1w {z18.s}, p0/z, [x14]
    ld1w {z19.s}, p0/z, [x14, #1, mul vl]
.if \beta_mode == 2
    fmul z16.s, z31.s, z16.s
    fmul z17.s, z31.s, z17.s
    fmul z18.s, z31.s, z18.s
    fmul z19.s, z31.s, z19.s
.endif
    fadd z0.s, z0.s, z16.s
    fadd z1.s, z1.s, z17.s
    fadd z2.s, z2.s, z18.s
    fadd z3.s, z3.s, z19.s
.endif
    st1w {z0.s}, p0, [x13]
    st1w {z1.s}, p0, [x13, #1, mul vl]
    st1w {z2.s}, p0, [x14]
    st1w {z3.s}, p0, [x14, #1, mul vl]
    add x13, x13, x6
    add x14, x14, x6
    add w12, w12, #1
    cmp w12, #16
    b.lo Lstore_f32_rows4\@
.endm

/* void ozaki_sme_f32_rowmajor(size_t kc, const float *pack_a, const float *pack_b,
 *     float *c, size_t a_groups, size_t b_groups, size_t ldc, int beta_mode,
 *     float alpha, float beta); */
.p2align 4
.globl _ozaki_sme_f32_rowmajor
.private_extern _ozaki_sme_f32_rowmajor
_ozaki_sme_f32_rowmajor:
    .cfi_startproc
    cbz x4, Lsrow_return
    cbz x5, Lsrow_return
    cbnz x0, Lsrow_enter
    cmp w7, #1
    b.ne Lsrow_enter
Lsrow_return:
    ret
Lsrow_enter:
    sme_save_frame
    sub sp, sp, #16
    stp s0, s1, [sp]
    sme_commit_lazy_save
    ldp w16, w17, [sp]
    add sp, sp, #16
    lsl x6, x6, #2                   // Row stride in bytes (ldc * 4).
    lsl x8, x0, #7                   // Group stride: kc * 32 floats in bytes.
    smstart
    ptrue p0.s
    dup z30.s, w16
    dup z31.s, w17
Lsrow_a_group:
    mov x9, x2                       // Current B group.
    mov x10, x5                      // Remaining B groups.
    mov x11, x3                      // Current C tile (row-major).
Lsrow_b_group:
    zero {za}
    accumulate_group_f32_4t x1, x9

    cbz w7, Lsrow_store4_beta0
    cmp w7, #1
    b.eq Lsrow_store4_beta1
    store_row_f32_4t 2
    b Lsrow_b_adv
Lsrow_store4_beta0:
    store_row_f32_4t 0
    b Lsrow_b_adv
Lsrow_store4_beta1:
    store_row_f32_4t 1
Lsrow_b_adv:
    add x9, x9, x8
    add x11, x11, #128               // Advance 32 columns along row.
    subs x10, x10, #1
    b.ne Lsrow_b_group
    add x1, x1, x8
    add x3, x3, x6, lsl #5           // Advance 32 rows.
    subs x4, x4, #1
    b.ne Lsrow_a_group
    smstop
    sme_restore_frame
    .cfi_endproc

/* void ozaki_sme_f64_probe_spin(size_t iters);
 * Pure-register FP64 FMOPA contention probe (zero memory traffic).
 * Preserves AAPCS64 callee-saved D8-D15 and commits any dormant lazy-save ZA. */
.p2align 4
.globl _ozaki_sme_f64_probe_spin
.private_extern _ozaki_sme_f64_probe_spin
_ozaki_sme_f64_probe_spin:
    .cfi_startproc
    cbnz x0, Lprobe_spin_enter
    ret
Lprobe_spin_enter:
    sme_save_frame
    sme_commit_lazy_save
    smstart
    zero {za}
    ptrue p0.d
    fmov z0.d, #1.0
Lprobe_spin_loop:
    fmopa za0.d, p0/m, p0/m, z0.d, z0.d
    fmopa za1.d, p0/m, p0/m, z0.d, z0.d
    fmopa za2.d, p0/m, p0/m, z0.d, z0.d
    fmopa za3.d, p0/m, p0/m, z0.d, z0.d
    subs x0, x0, #1
    b.ne Lprobe_spin_loop
    smstop
    sme_restore_frame
    .cfi_endproc

#ifdef OZAKI_SME_ABI_TEST
.set probe_save_area, 48
.set probe_canary, probe_save_area + 16 * 64
.set probe_frame_size, probe_canary + 16

single_tile_wrapper _ozaki_sme_f64_test_abi, _ozaki_sme_f64_test_macro_abi

.macro sme_probe_abi symbol, target, direct
.p2align 4
.globl \symbol
.private_extern \symbol
\symbol:
    .cfi_startproc
    sme_save_frame
    sme_commit_lazy_save
    sub sp, sp, #probe_frame_size
.if \direct
    stp d0, d1, [sp, #32]
.endif
    add x9, sp, #probe_save_area
    mov x10, #16
    stp x9, x10, [sp]
    stp xzr, xzr, [x9]
    stp xzr, xzr, [x9, #16]
    stp xzr, xzr, [x9, #32]
    stp xzr, xzr, [x9, #48]
    mov x9, #0x4321
    str x9, [sp, #probe_canary]
    /* No-op calls return with ZA dormant and the save untouched. */
    mov x9, #1
    cbz x4, Lprobe_expected_state\@
    cbz x5, Lprobe_expected_state\@
.if \direct
    cbnz x0, Lprobe_dir_active\@
    cmp w7, #1
    b.eq Lprobe_expected_state\@
Lprobe_dir_active\@:
    mov x9, #0
.else
    cmp w7, #0
    ccmp x0, #0, #0, ne
    cset x9, eq
.endif
Lprobe_expected_state\@:
    str x9, [sp, #16]

    smstart
    zero {za}
    ptrue p0.b
    mov z0.b, #0x5a
    mov w12, #0
    mova za0h.b[w12, 0], p0/m, z0.b
    smstop sm
    mov x9, sp
    msr TPIDR2_EL0, x9

    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov \reg, x9
    add x9, x9, #1
.endr
.if \direct
    ldp d0, d1, [sp, #32]
.endif
    bl \target

    ldr x9, [sp, #16]
    mrs x10, SVCR
    mov w0, #1
    cmp x10, x9, lsl #1
    b.ne Lprobe_done\@
    mrs x10, TPIDR2_EL0
    mov x11, sp
    cmp x9, #0
    csel x11, x11, xzr, ne
    mov w0, #2
    cmp x10, x11
    b.ne Lprobe_done\@

    mov w0, #3
    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov x10, \reg
    cmp x10, x9
    b.ne Lprobe_done\@
    add x9, x9, #1
.endr

    ldr x9, [sp, #16]
    mov w10, #0x5a
    cmp x9, #0
    csel w10, wzr, w10, ne
    add x9, sp, #probe_save_area
    mov x11, #64
    mov w0, #4
Lprobe_check_slice\@:
    ldrb w12, [x9], #1
    cmp w12, w10
    b.ne Lprobe_done\@
    subs x11, x11, #1
    b.ne Lprobe_check_slice\@
    ldr x10, [sp, #probe_canary]
    mov x9, #0x4321
    cmp x10, x9
    b.ne Lprobe_done\@
    mov w0, #0
Lprobe_done\@:
    msr TPIDR2_EL0, xzr
    smstop
    add sp, sp, #probe_frame_size
    sme_restore_frame
    .cfi_endproc
.endm

sme_probe_abi _ozaki_sme_f64_test_macro_abi, _ozaki_sme_f64_macro, 0
sme_probe_abi _ozaki_sme_f64_test_colmajor_abi, _ozaki_sme_f64_colmajor, 1
sme_probe_abi _ozaki_sme_f64_test_rowmajor_abi, _ozaki_sme_f64_rowmajor, 1
sme_probe_abi _ozaki_sme_f32_test_macro_abi, _ozaki_sme_f32_macro, 0
sme_probe_abi _ozaki_sme_f32_test_colmajor_abi, _ozaki_sme_f32_colmajor, 1
sme_probe_abi _ozaki_sme_f32_test_rowmajor_abi, _ozaki_sme_f32_rowmajor, 1

/* int ozaki_sme_f64_test_probe_spin_abi(size_t iters); */
.p2align 4
.globl _ozaki_sme_f64_test_probe_spin_abi
.private_extern _ozaki_sme_f64_test_probe_spin_abi
_ozaki_sme_f64_test_probe_spin_abi:
    .cfi_startproc
    sme_save_frame
    sme_commit_lazy_save
    sub sp, sp, #probe_frame_size
    add x9, sp, #probe_save_area
    mov x10, #16
    stp x9, x10, [sp]
    stp xzr, xzr, [x9]
    stp xzr, xzr, [x9, #16]
    stp xzr, xzr, [x9, #32]
    stp xzr, xzr, [x9, #48]
    mov x9, #0x4321
    str x9, [sp, #probe_canary]
    cmp x0, #0
    cset x9, eq
    str x9, [sp, #16]

    smstart
    zero {za}
    ptrue p0.b
    mov z0.b, #0x5a
    mov w12, #0
    mova za0h.b[w12, 0], p0/m, z0.b
    smstop sm
    mov x9, sp
    msr TPIDR2_EL0, x9

    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov \reg, x9
    add x9, x9, #1
.endr
    bl _ozaki_sme_f64_probe_spin

    ldr x9, [sp, #16]
    mrs x10, SVCR
    mov w0, #1
    cmp x10, x9, lsl #1
    b.ne Lspin_probe_done
    mrs x10, TPIDR2_EL0
    mov x11, sp
    cmp x9, #0
    csel x11, x11, xzr, ne
    mov w0, #2
    cmp x10, x11
    b.ne Lspin_probe_done

    mov w0, #3
    mov x9, #0x1234
.irp reg, d8,d9,d10,d11,d12,d13,d14,d15
    fmov x10, \reg
    cmp x10, x9
    b.ne Lspin_probe_done
    add x9, x9, #1
.endr

    ldr x9, [sp, #16]
    mov w10, #0x5a
    cmp x9, #0
    csel w10, wzr, w10, ne
    add x9, sp, #probe_save_area
    mov x11, #64
    mov w0, #4
Lspin_probe_check_slice:
    ldrb w12, [x9], #1
    cmp w12, w10
    b.ne Lspin_probe_done
    subs x11, x11, #1
    b.ne Lspin_probe_check_slice
    ldr x10, [sp, #probe_canary]
    mov x9, #0x4321
    cmp x10, x9
    b.ne Lspin_probe_done
    mov w0, #0
Lspin_probe_done:
    msr TPIDR2_EL0, xzr
    smstop
    add sp, sp, #probe_frame_size
    sme_restore_frame
    .cfi_endproc
#endif

.subsections_via_symbols
#endif /* Darwin arm64 */
