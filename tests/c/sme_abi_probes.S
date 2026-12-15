/* Check callee-saved registers and dormant ZA preservation on the production kernels. */
#if defined(__APPLE__) && defined(__aarch64__)
.text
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

.arch armv9.2-a+sme+sme-f64f64
#include "../../csrc/sme/ozaki_sme_frame.h"

.set probe_save_area, 48
.set probe_canary, probe_save_area + 16 * 64
.set probe_frame_size, probe_canary + 16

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

.subsections_via_symbols
#endif
