"""Phase 2 pytest cross-verification for Metal MPP backend."""

from __future__ import annotations

import numpy as np
import pytest

import metal_ozaki
from metal_ozaki._lib import (
    OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_FIXED_MOD1_128,
    OZAKI_CRT_FIXED_MOD1_96,
    OZAKI_CRT_LIMB16,
    OZAKI_DIST_PHI,
    OZAKI_DIST_UNIFORM,
    OZAKI_SCALE_ACCU,
    OZAKI_SCALE_FAST,
)
from metal_ozaki.metal import (
    OZAKI_METAL_PIPE_FULL_GPU,
    OZAKI_METAL_PIPE_HYBRID_REF,
    MetalContext,
    metal_is_available,
)

pytestmark = pytest.mark.skipif(
    not metal_is_available(),
    reason="Metal GPU not accessible in sandboxed execution",
)


@pytest.fixture(scope="module")
def mtl_ctx():
    return MetalContext()


@pytest.mark.parametrize("shape", [(19, 23, 17), (37, 53, 71), (64, 64, 64)])
@pytest.mark.parametrize("s", [14, 16, 24])
@pytest.mark.parametrize("pipe", [OZAKI_METAL_PIPE_HYBRID_REF, OZAKI_METAL_PIPE_FULL_GPU])
def test_metal_matches_c11_exact_zero_ulp(mtl_ctx, shape, s, pipe):
    M, N, K = shape
    A = metal_ozaki.generate_matrix(M, K, OZAKI_DIST_PHI, 1.0, seed=31 + M + s)
    B = metal_ozaki.generate_matrix(K, N, OZAKI_DIST_PHI, 1.0, seed=47 + N + s)
    C_cpu = metal_ozaki.dgemm_ref(A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_EXACT_INT)
    C_gpu = mtl_ctx.dgemm(A, B, s=s, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_LIMB16, pipe_mode=pipe)
    assert np.array_equal(C_gpu.view(np.uint64), C_cpu.view(np.uint64))


@pytest.mark.parametrize("crt_mode", [OZAKI_CRT_FIXED_MOD1_96, OZAKI_CRT_FIXED_MOD1_128])
def test_metal_fixed_mod1_matches_c11_zero_ulp(mtl_ctx, crt_mode):
    A = metal_ozaki.generate_matrix(45, 51, OZAKI_DIST_UNIFORM, 0.0, seed=11)
    B = metal_ozaki.generate_matrix(51, 39, OZAKI_DIST_UNIFORM, 0.0, seed=22)
    C_cpu = metal_ozaki.dgemm_ref(A, B, s=16, scale_mode=OZAKI_SCALE_FAST, crt_mode=crt_mode)
    C_gpu = mtl_ctx.dgemm(A, B, s=16, scale_mode=OZAKI_SCALE_FAST, crt_mode=crt_mode, pipe_mode=OZAKI_METAL_PIPE_FULL_GPU)
    assert np.array_equal(C_gpu.view(np.uint64), C_cpu.view(np.uint64))


@pytest.mark.parametrize("case_name,K", [
    ("k1025_plus1", 1025),
    ("k4096_zpad_plus1", 4096),
    ("k4096_mixed_sign", 4096),
    ("k4096_neg127x127", 4096),
])
def test_metal_long_k_lowbit_mod_u8_exact(mtl_ctx, case_name, K):
    M, N = 32, 32
    moduli = (256, 255, 253, 191)
    A = np.zeros((M, K), dtype=np.int8)
    B = np.zeros((N, K), dtype=np.int8)

    if case_name == "k1025_plus1":
        A[:, :1024] = -128
        B[:, :1024] = -128
        A[:, 1024] = 1
        B[:, 1024] = 1
    elif case_name == "k4096_zpad_plus1":
        A[:, :1024] = -128
        B[:, :1024] = -128
        for i in range(M):
            A[i, 1024] = (i % 7) + 1
        B[:, 1024] = 1
    elif case_name == "k4096_mixed_sign":
        A[:, :1024] = -128
        B[:, :1024] = -128
        for i in range(M):
            A[i, 1024] = (i % 7) + 1
        B[:, 1024] = 1
        A[:, 1025:2048] = -128
        B[:, 1025:2048] = 127
        A[:, 2048:3072] = 127
        B[:, 2048:3072] = -127
        A[:, 3072:] = 127
        B[:, 3072:] = 127
    else:
        A[:, :] = -127
        B[:, :] = 127

    A_batch = np.broadcast_to(A, (len(moduli), M, K)).copy()
    B_batch = np.broadcast_to(B, (len(moduli), N, K)).copy()

    # Pass unsafe 65536 explicitly; host guardrail must clamp to max_safe_k_block
    C_u8 = mtl_ctx.int8_gemm_mod_u8(A_batch, B_batch, moduli, k_block_size=65536)
    exact_i64 = A.astype(np.int64) @ B.astype(np.int64).T
    for bi, m in enumerate(moduli):
        expected = np.mod(exact_i64, m).astype(np.uint8)
        assert np.array_equal(C_u8[bi], expected)


@pytest.mark.parametrize("K", [1025, 4096])
def test_metal_long_k_fp64_full_gpu_zero_ulp(mtl_ctx, K):
    A = metal_ozaki.generate_matrix(32, K, OZAKI_DIST_PHI, 0.5, seed=700 + K)
    B = metal_ozaki.generate_matrix(K, 32, OZAKI_DIST_PHI, 0.5, seed=800 + K)
    C_cpu = metal_ozaki.dgemm_ref(A, B, s=16, scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16, k_block_size=1024)
    C_gpu = mtl_ctx.dgemm(A, B, s=16, scale_mode=OZAKI_SCALE_FAST, crt_mode=OZAKI_CRT_LIMB16, k_block_size=65536)
    assert np.array_equal(C_gpu.view(np.uint64), C_cpu.view(np.uint64))


@pytest.mark.parametrize("crt_mode", [OZAKI_CRT_LIMB16, OZAKI_CRT_FIXED_MOD1_128, OZAKI_CRT_FIXED_MOD1_96])
def test_metal_fixed_mod1_sparse_overlap_zero_ulp(mtl_ctx, crt_mode):
    import math
    t50 = math.ldexp(1.0, -50)
    A50 = np.array([[1.0, t50, 0.0]], dtype=np.float64)
    B50 = np.array([[0.0], [t50], [1.0]], dtype=np.float64)
    C_cpu = metal_ozaki.dgemm_ref(A50, B50, s=14, scale_mode=OZAKI_SCALE_ACCU, crt_mode=crt_mode)
    C_gpu = mtl_ctx.dgemm(A50, B50, s=14, scale_mode=OZAKI_SCALE_ACCU, crt_mode=crt_mode, pipe_mode=OZAKI_METAL_PIPE_FULL_GPU)
    assert np.array_equal(C_gpu.view(np.uint64), C_cpu.view(np.uint64))
    assert C_gpu[0, 0] == math.ldexp(1.0, -100)

    # Native FIXED_MOD1_96 within provable s<=10
    t35 = math.ldexp(1.0, -35)
    A35 = np.array([[1.0, t35, 0.0]], dtype=np.float64)
    B35 = np.array([[0.0], [t35], [1.0]], dtype=np.float64)
    C_cpu10 = metal_ozaki.dgemm_ref(A35, B35, s=10, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_FIXED_MOD1_96)
    C_gpu10 = mtl_ctx.dgemm(A35, B35, s=10, scale_mode=OZAKI_SCALE_ACCU, crt_mode=OZAKI_CRT_FIXED_MOD1_96, pipe_mode=OZAKI_METAL_PIPE_FULL_GPU)
    assert np.array_equal(C_gpu10.view(np.uint64), C_cpu10.view(np.uint64))
    assert C_gpu10[0, 0] == math.ldexp(1.0, -70)


@pytest.mark.parametrize("pipe", [OZAKI_METAL_PIPE_HYBRID_REF, OZAKI_METAL_PIPE_FULL_GPU])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_metal_dgemm_rejects_nonfinite(mtl_ctx, pipe, bad_val):
    with pytest.raises(RuntimeError):
        mtl_ctx.dgemm(np.array([[bad_val]], dtype=np.float64), np.array([[1.0]], dtype=np.float64), pipe_mode=pipe)
    with pytest.raises(RuntimeError):
        mtl_ctx.dgemm(np.array([[1.0]], dtype=np.float64), np.array([[bad_val]], dtype=np.float64), pipe_mode=pipe)


def test_metal_public_api_validation_and_mod256_boundary(mtl_ctx):
    a_ok = np.array([[[-1]]], dtype=np.int8)
    b_ok = np.array([[[1]]], dtype=np.int8)
    out256 = mtl_ctx.int8_gemm_mod_u8(a_ok, b_ok, [256])
    assert int(out256[0, 0, 0]) == 255

    for bad_mods in ([0], [1], [257], [-1], [255.5], [True], [255, 253]):
        with pytest.raises(ValueError):
            mtl_ctx.int8_gemm_mod_u8(a_ok, b_ok, bad_mods)

    with pytest.raises(ValueError):
        mtl_ctx.int8_gemm_mod_u8(a_ok, np.zeros((1, 1, 2), dtype=np.int8), [255])
    with pytest.raises(ValueError):
        mtl_ctx.int8_gemm_mod_u8(a_ok, np.zeros((2, 1, 1), dtype=np.int8), [255])
    with pytest.raises(ValueError):
        mtl_ctx.int8_gemm_raw(a_ok, np.zeros((1, 1, 2), dtype=np.int8))
    with pytest.raises(ValueError):
        mtl_ctx.int8_gemm_raw(np.zeros((1, 1, 1, 1), dtype=np.int8), b_ok)
    with pytest.raises(ValueError):
        mtl_ctx.dgemm(np.zeros((2, 3)), np.zeros((4, 2)))
    with pytest.raises(ValueError):
        mtl_ctx.dgemm(np.zeros((2,)), np.zeros((2, 2)))


def test_metal_validation_survives_python_O():
    import os
    from pathlib import Path
    import subprocess
    import sys

    py_dir = str(Path(__file__).resolve().parents[2] / "wrappers" / "python")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_dir}{os.pathsep}{existing_pp}" if existing_pp else py_dir

    code = (
        "import numpy as np\n"
        "from metal_ozaki.metal import MetalContext\n"
        "ctx = MetalContext()\n"
        "for fn in (\n"
        "    lambda: ctx.int8_gemm_mod_u8(np.array([[[-1]]], np.int8), np.array([[[1]]], np.int8), [257]),\n"
        "    lambda: ctx.int8_gemm_raw(np.zeros((1, 2, 3), np.int8), np.zeros((2, 2, 3), np.int8)),\n"
        "    lambda: ctx.dgemm(np.zeros((2, 3)), np.zeros((4, 2))),\n"
        "):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('Expected ValueError under python -O')\n"
        "print('OPT_O_VALIDATION_OK')\n"
    )
    res = subprocess.run(
        [sys.executable, "-O", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "OPT_O_VALIDATION_OK" in res.stdout


def test_int8_plane_validation_rejects_bool_float_complex_and_overflow(mtl_ctx):
    ok = np.array([[[1]]], dtype=np.int8)
    for bad in (
        np.array([[[True]]], dtype=np.bool_),
        np.array([[[1.5]]], dtype=np.float64),
        np.array([[[1 + 2j]]], dtype=np.complex128),
    ):
        with pytest.raises(TypeError):
            mtl_ctx.int8_gemm_raw(bad, ok)
        with pytest.raises(TypeError):
            mtl_ctx.int8_gemm_raw(ok, bad)
        with pytest.raises(TypeError):
            mtl_ctx.int8_gemm_mod_u8(bad, ok, [255])
        with pytest.raises(TypeError):
            mtl_ctx.phase3_baseline(bad, ok, [255])

    overflow = np.array([[[200]]], dtype=np.int32)
    with pytest.raises(ValueError):
        mtl_ctx.int8_gemm_raw(overflow, ok)
    with pytest.raises(ValueError):
        mtl_ctx.int8_gemm_mod_u8(ok, overflow, [255])
    with pytest.raises(ValueError):
        mtl_ctx.phase3_baseline(overflow, ok, [255])
