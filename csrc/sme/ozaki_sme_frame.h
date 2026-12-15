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
