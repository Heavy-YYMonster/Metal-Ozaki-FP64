"""Bit-exact tests for the 3-level FastMM memory-cap escalation ladder."""

from __future__ import annotations

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pytest

from metal_ozaki import fastmm, metal


@pytest.fixture(scope="module")
def metal_ctx():
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available() or not all(
        hasattr(lib, name)
        for name in ("ozaki_metal_dgemm_fastmm", "ozaki_metal_zgemm_2m_fastmm")
    ):
        pytest.skip("Metal with FastMM support is unavailable")
    with metal.MetalContext() as ctx:
        yield ctx


def _bits(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array).view(np.uint64)


def _rand_matrix(rng: np.random.Generator, shape: tuple[int, int], is_complex: bool) -> np.ndarray:
    arr = rng.standard_normal(shape)
    if is_complex:
        arr = arr + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(arr, dtype=np.complex128 if is_complex else np.float64)


def _page_aligned_matrix(
    rng: np.random.Generator, shape: tuple[int, int], is_complex: bool
) -> np.ndarray:
    page = os.sysconf("SC_PAGE_SIZE")
    dtype = np.complex128 if is_complex else np.float64
    item = np.dtype(dtype).itemsize
    nbytes = shape[0] * shape[1] * item
    raw = np.empty(nbytes + page, dtype=np.uint8)
    off = (-raw.ctypes.data) % page
    arr = np.ndarray(shape, dtype=dtype, buffer=raw, offset=off)
    if is_complex:
        arr[:] = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    else:
        arr[:] = rng.standard_normal(shape)
    return arr


def _standard_ref(
    ctx: metal.MetalContext,
    a: np.ndarray,
    b: np.ndarray,
    c0: np.ndarray,
    *,
    alpha,
    beta,
    s: int,
    is_complex: bool,
) -> np.ndarray:
    ref = np.array(c0, order="C", copy=True)
    if is_complex:
        ctx.zgemm(
            np.ascontiguousarray(a),
            np.ascontiguousarray(b),
            alpha=alpha,
            beta=beta,
            C=ref,
            s=s,
            backend="metal",
            algo="2m",
            imbalance_delta_bits=0,
        )
    else:
        ctx.gemm(
            np.ascontiguousarray(a),
            np.ascontiguousarray(b),
            alpha=alpha,
            beta=beta,
            C=ref,
            s=s,
            backend="metal",
        )
    return ref


@pytest.mark.parametrize("is_complex,s,cap_mb", [
    (False, 14, 18),
    (False, 16, 20),
    (True, 15, 36),
    (True, 18, 42),
])
def test_tier1_auto_winograd_fusion1_under_memcap(
    metal_ctx, monkeypatch, is_complex, s, cap_mb
):
    rng = np.random.default_rng(100 + s + (50 if is_complex else 0))
    n = 768
    a = _rand_matrix(rng, (n, n), is_complex)
    b = _rand_matrix(rng, (n, n), is_complex)
    c0 = _rand_matrix(rng, (n, n), is_complex)
    alpha = (0.3 - 0.7j) if is_complex else -1.0
    beta = (-0.4 + 0.2j) if is_complex else 1.0

    monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)

    ref = _standard_ref(metal_ctx, a, b, c0, alpha=alpha, beta=beta, s=s, is_complex=is_complex)
    c_base = c0.copy()
    _, base_info = metal_ctx.gemm_fastmm(
        a, b, alpha=alpha, beta=beta, C=c_base, s=s, algo="auto", return_info=True
    )
    np.testing.assert_array_equal(_bits(c_base), _bits(ref))

    monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", str(cap_mb))
    c_t1 = c0.copy()
    _, t1_info = metal_ctx.gemm_fastmm(
        a, b, alpha=alpha, beta=beta, C=c_t1, s=s, algo="auto", return_info=True
    )
    np.testing.assert_array_equal(_bits(c_t1), _bits(ref))
    assert t1_info["algo_used"] == fastmm.OZAKI_FASTMM_ALGO_WINOGRAD
    assert t1_info["algo_name"] == "winograd"
    assert t1_info["tensor_rank"] == 7
    assert t1_info["winograd_slices_used"] == (2 * s if is_complex else s)
    assert t1_info["total_workspace_bytes"] <= (cap_mb << 20)
    assert t1_info["total_workspace_bytes"] < base_info["total_workspace_bytes"]


@pytest.mark.parametrize("is_complex,shape,s,alpha,beta", [
    (False, (512, 512, 512), 14, 1.0, 0.0),
    (False, (512, 512, 512), 16, 0.1, 0.3),
    (False, (512, 512, 512), 20, -1.0, 1.0),
    (False, (257, 257, 257), 16, 0.1, 0.3),
    (False, (579, 613, 541), 16, -0.75, 0.25),
    (False, (1024, 384, 640), 14, 1.0, 0.0),
    (True, (512, 512, 512), 15, 1.0 + 0.0j, 0.0 + 0.0j),
    (True, (512, 512, 512), 18, 0.3 - 0.7j, -0.4 + 0.2j),
    (True, (512, 512, 512), 20, -1.0 + 0.5j, 0.25 - 0.125j),
    (True, (579, 613, 541), 18, 0.3 - 0.7j, -0.4 + 0.2j),
])
def test_tier2_blocked_winograd_block_dim_bit_exact(
    metal_ctx, monkeypatch, is_complex, shape, s, alpha, beta
):
    m, n, k = shape
    rng = np.random.default_rng(200 + m + n + k + s + (1000 if is_complex else 0))
    # Include padded row strides to exercise sentinel preservation & odd lda/ldb/ldc
    a_store = _rand_matrix(rng, (m, k + 5), is_complex)
    b_store = _rand_matrix(rng, (k, n + 7), is_complex)
    c_store = _rand_matrix(rng, (m, n + 9), is_complex)
    a = a_store[:, :k]
    b = b_store[:, :n]
    c = c_store[:, :n]
    pad_before = _bits(c_store[:, n:]).copy()

    ref = _standard_ref(metal_ctx, a, b, c, alpha=alpha, beta=beta, s=s, is_complex=is_complex)

    monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_BLOCK_DIM", "256")
    out, info = metal_ctx.gemm_fastmm(
        a, b, alpha=alpha, beta=beta, C=c, s=s, algo="auto", return_info=True
    )
    assert out is c
    np.testing.assert_array_equal(_bits(c), _bits(ref))
    np.testing.assert_array_equal(_bits(c_store[:, n:]), pad_before)
    assert info["algo_used"] == fastmm.OZAKI_FASTMM_ALGO_WINOGRAD
    assert info["tensor_rank"] == 7
    assert info["winograd_slices_used"] == (2 * s if is_complex else s)


@pytest.mark.parametrize("is_complex,s,cap_mb", [
    (False, 16, 8),
    (True, 18, 14),
])
def test_tier2_auto_triggered_by_tight_memcap(
    metal_ctx, monkeypatch, is_complex, s, cap_mb
):
    rng = np.random.default_rng(300 + s + (50 if is_complex else 0))
    n = 768
    a = _rand_matrix(rng, (n, n), is_complex)
    b = _rand_matrix(rng, (n, n), is_complex)
    c0 = _rand_matrix(rng, (n, n), is_complex)
    alpha = (0.3 - 0.7j) if is_complex else -1.0
    beta = (-0.4 + 0.2j) if is_complex else 1.0

    ref = _standard_ref(metal_ctx, a, b, c0, alpha=alpha, beta=beta, s=s, is_complex=is_complex)

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", str(cap_mb))
    c = c0.copy()
    _, info = metal_ctx.gemm_fastmm(
        a, b, alpha=alpha, beta=beta, C=c, s=s, algo="auto", return_info=True
    )
    np.testing.assert_array_equal(_bits(c), _bits(ref))
    assert info["algo_used"] == fastmm.OZAKI_FASTMM_ALGO_WINOGRAD
    assert info["tensor_rank"] == 7
    assert info["total_workspace_bytes"] <= (cap_mb << 20)


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("where", ["A", "B", "C"])
def test_tier2_late_tile_nonfinite_leaves_c_untouched(
    metal_ctx, monkeypatch, is_complex, where
):
    rng = np.random.default_rng(400 + (50 if is_complex else 0))
    n = 512
    a = _rand_matrix(rng, (n, n), is_complex)
    b = _rand_matrix(rng, (n, n), is_complex)
    c = _rand_matrix(rng, (n, n), is_complex)
    target = {"A": a, "B": b, "C": c}[where]
    target[n - 2, n - 2] = (np.nan + 0j if where != "B" else np.inf + 0j) if is_complex else (
        np.nan if where != "B" else np.inf
    )
    before = _bits(c).copy()

    monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_BLOCK_DIM", "256")
    with pytest.raises(RuntimeError, match=r"rc=-1"):
        metal_ctx.gemm_fastmm(a, b, beta=1.0, C=c, algo="auto")
    np.testing.assert_array_equal(_bits(c), before)


@pytest.mark.parametrize("is_complex", [False, True])
def test_tier2_zero_beta_ignores_nan_c(metal_ctx, monkeypatch, is_complex):
    rng = np.random.default_rng(450 + (50 if is_complex else 0))
    n = 512
    s = 18 if is_complex else 16
    a = _rand_matrix(rng, (n, n), is_complex)
    b = _rand_matrix(rng, (n, n), is_complex)
    c_clean = np.zeros((n, n), dtype=np.complex128 if is_complex else np.float64)
    ref = _standard_ref(
        metal_ctx, a, b, c_clean, alpha=1.0, beta=0.0, s=s, is_complex=is_complex
    )

    c = np.full((n, n), np.nan, dtype=np.complex128 if is_complex else np.float64)
    beta = complex(-0.0, -0.0) if is_complex else -0.0

    monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_BLOCK_DIM", "256")
    metal_ctx.gemm_fastmm(a, b, alpha=1.0, beta=beta, C=c, s=s, algo="auto")
    np.testing.assert_array_equal(_bits(c), _bits(ref))


@pytest.mark.parametrize("is_complex,s", [(False, 16), (True, 18)])
def test_tier1c_standard_fallback_and_explicit_oom(
    metal_ctx, monkeypatch, is_complex, s
):
    rng = np.random.default_rng(500 + s)
    n = 512
    a = _rand_matrix(rng, (n, n), is_complex)
    b = _rand_matrix(rng, (n, n), is_complex)
    c0 = _rand_matrix(rng, (n, n), is_complex)
    alpha = (0.3 - 0.7j) if is_complex else -1.0
    beta = (-0.4 + 0.2j) if is_complex else 1.0

    ref = _standard_ref(metal_ctx, a, b, c0, alpha=alpha, beta=beta, s=s, is_complex=is_complex)

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "1")

    c_auto = c0.copy()
    _, info = metal_ctx.gemm_fastmm(
        a, b, alpha=alpha, beta=beta, C=c_auto, s=s, algo="auto", return_info=True
    )
    np.testing.assert_array_equal(_bits(c_auto), _bits(ref))
    assert info["algo_used"] == fastmm.OZAKI_FASTMM_ALGO_AUTO
    assert info["tensor_rank"] == 0
    assert info["standard_slices_used"] == (2 * s if is_complex else s)
    assert info["total_workspace_bytes"] <= (1 << 20)

    for explicit_algo in ("winograd", "smirnov", "wino_smirnov"):
        c_expl = c0.copy()
        before = _bits(c_expl).copy()
        with pytest.raises(RuntimeError, match=r"rc=-2"):
            metal_ctx.gemm_fastmm(
                a, b, alpha=alpha, beta=beta, C=c_expl, s=s, algo=explicit_algo
            )
        np.testing.assert_array_equal(_bits(c_expl), before)


@pytest.mark.parametrize("profile", ["performance", "balanced", "background"])
@pytest.mark.parametrize("is_complex", [False, True])
def test_resource_profiles_fastmm_bit_exact(monkeypatch, profile, is_complex):
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")

    monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)

    rng = np.random.default_rng(600 + len(profile) + (50 if is_complex else 0))
    n = 384
    s = 18 if is_complex else 16
    a = _rand_matrix(rng, (n, n), is_complex)
    b = _rand_matrix(rng, (n, n), is_complex)
    c0 = _rand_matrix(rng, (n, n), is_complex)
    alpha = (0.5 - 0.25j) if is_complex else -0.5
    beta = (0.25 + 0.125j) if is_complex else 0.75

    with metal.MetalContext(profile=profile) as ctx:
        ref = _standard_ref(ctx, a, b, c0, alpha=alpha, beta=beta, s=s, is_complex=is_complex)
        c = c0.copy()
        _, info = ctx.gemm_fastmm(
            a, b, alpha=alpha, beta=beta, C=c, s=s, algo="auto", return_info=True
        )
        np.testing.assert_array_equal(_bits(c), _bits(ref))
        assert info["total_workspace_bytes"] > 0


def test_p1_1_repeated_calls_oversized_cache_no_false_oom(monkeypatch):
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    monkeypatch.delenv("OZAKI_WINO_FUSED", raising=False)

    rng = np.random.default_rng(701)
    with metal.MetalContext(profile="balanced") as ctx:
        real_seq = [
            (256, 64, 64, 5),
            (128, 512, 128, 3),
            (192, 512, 64, 3),
            (256, 64, 64, 5),
            (128, 512, 128, 3),
            (256, 64, 512, 1),
            (64, 256, 64, 1),
        ]
        for m, n, k, cap_mb in real_seq:
            a = _page_aligned_matrix(rng, (m, k), False)
            b = _page_aligned_matrix(rng, (k, n), False)
            c = _page_aligned_matrix(rng, (m, n), False)
            c0 = c.copy()
            monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
            ref = _standard_ref(ctx, a, b, c0, alpha=1.0, beta=0.0, s=16, is_complex=False)

            monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", str(cap_mb))
            _, info = ctx.gemm_fastmm(
                a, b, alpha=1.0, beta=0.0, C=c, s=16, algo="winograd", return_info=True
            )
            np.testing.assert_array_equal(_bits(c), _bits(ref))
            assert info["total_workspace_bytes"] <= (cap_mb << 20)

        z_seq = [
            (256, 64, 64, 6),
            (64, 256, 128, 4),
            (256, 64, 64, 6),
            (64, 256, 128, 4),
        ]
        for m, n, k, cap_mb in z_seq:
            a = _page_aligned_matrix(rng, (m, k), True)
            b = _page_aligned_matrix(rng, (k, n), True)
            c = _page_aligned_matrix(rng, (m, n), True)
            c0 = c.copy()
            monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
            ref = _standard_ref(ctx, a, b, c0, alpha=1.0, beta=0.0, s=18, is_complex=True)

            monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", str(cap_mb))
            _, info = ctx.gemm_fastmm(
                a, b, alpha=1.0, beta=0.0, C=c, s=18, algo="winograd", return_info=True
            )
            np.testing.assert_array_equal(_bits(c), _bits(ref))
            assert info["total_workspace_bytes"] <= (cap_mb << 20)


@pytest.mark.parametrize("profile", ["balanced", "background"])
def test_p1_2_live_workspace_respects_cap_with_scaling_and_counters(monkeypatch, profile):
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    monkeypatch.delenv("OZAKI_WINO_FUSED", raising=False)

    rng = np.random.default_rng(702 + len(profile))
    with metal.MetalContext(profile=profile) as ctx:
        a1 = _page_aligned_matrix(rng, (256, 64), False)
        b1 = _page_aligned_matrix(rng, (64, 64), False)
        c1 = _page_aligned_matrix(rng, (256, 64), False)
        ref1 = _standard_ref(ctx, a1, b1, c1.copy(), alpha=1.0, beta=0.0, s=16, is_complex=False)
        monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "5")
        ctx.gemm_fastmm(a1, b1, beta=0.0, C=c1, s=16, algo="winograd", return_info=False)
        np.testing.assert_array_equal(_bits(c1), _bits(ref1))

        a2 = _page_aligned_matrix(rng, (64, 128), False)
        b2 = _page_aligned_matrix(rng, (128, 608), False)
        c2 = _page_aligned_matrix(rng, (64, 608), False)
        ref2 = _standard_ref(ctx, a2, b2, c2.copy(), alpha=1.0, beta=1.0, s=16, is_complex=False)
        monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "3")
        _, info = ctx.gemm_fastmm(
            a2, b2, beta=1.0, C=c2, s=16, algo="winograd", return_info=True
        )
        np.testing.assert_array_equal(_bits(c2), _bits(ref2))
        assert info["total_workspace_bytes"] <= (3 << 20)


@pytest.mark.parametrize("is_complex,s", [(False, 16), (True, 18)])
def test_p1_3_tier1c_infeasible_budget_returns_oom_preserves_c(
    metal_ctx, monkeypatch, is_complex, s
):
    m, n, k = 262144, 4, 4  # buf_mu alone is 1 MiB -> even min 3D tile > 1 MiB cap
    dtype = np.complex128 if is_complex else np.float64
    a = np.full((m, k), 0.25 + 0.125j if is_complex else 0.25, dtype=dtype)
    b = np.full((k, n), -0.5 + 0.25j if is_complex else -0.5, dtype=dtype)
    c = np.full((m, n), 1.75 - 0.5j if is_complex else 1.75, dtype=dtype)
    before = _bits(c).copy()

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "1")
    with pytest.raises(RuntimeError, match=r"rc=-2"):
        metal_ctx.gemm_fastmm(a, b, beta=1.0, C=c, s=s, algo="auto")
    np.testing.assert_array_equal(_bits(c), before)


def test_p2_1_cold_and_warm_no_info_skips_counter_reserve(monkeypatch):
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    rng = np.random.default_rng(704)

    with metal.MetalContext(profile="balanced") as ctx:
        active_tile_fn = lib.ozaki_smirnov_active_tile
        active_tile_fn.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
        active_tile_fn.restype = None
        tm, tn = ct.c_int(32), ct.c_int(32)
        active_tile_fn(ctx._ptr, ct.byref(tm), ct.byref(tn))
        # Tile-aware boundary shape: fits 2 MiB unfused without 32 KiB counter, exceeds with it
        m, n, k = (32, 76, 124) if tm.value >= 64 else (32, 72, 192)
        a = _page_aligned_matrix(rng, (m, k), False)
        b = _page_aligned_matrix(rng, (k, n), False)
        c_cold = _page_aligned_matrix(rng, (m, n), False)
        c_warm = c_cold.copy()

        ref = _standard_ref(ctx, a, b, c_cold.copy(), alpha=1.0, beta=0.0, s=16, is_complex=False)
        trim_fn = lib.ozaki_smirnov_trim_workspace
        trim_fn.argtypes = [ct.c_void_p]
        trim_fn.restype = None
        trim_fn(ctx._ptr)
        monkeypatch.setenv("OZAKI_WINO_FUSED", "0")
        monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "2")
        ctx.gemm_fastmm(a, b, beta=0.0, C=c_cold, s=16, algo="winograd", return_info=False)
        np.testing.assert_array_equal(_bits(c_cold), _bits(ref))

        # Populate counter_buf via a profiled call, then confirm warm out_info=None still fits 2 MiB
        monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "4")
        c_prof = c_warm.copy()
        _, prof_info = ctx.gemm_fastmm(
            a, b, beta=0.0, C=c_prof, s=16, algo="winograd", return_info=True
        )
        np.testing.assert_array_equal(_bits(c_prof), _bits(ref))
        assert prof_info["total_workspace_bytes"] <= (4 << 20)

        monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "2")
        ctx.gemm_fastmm(a, b, beta=0.0, C=c_warm, s=16, algo="winograd", return_info=False)
        np.testing.assert_array_equal(_bits(c_warm), _bits(ref))


def test_p2_4_exact_extra_scratch_estimator_tracks_cap_tiers(monkeypatch):
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")

    est_fn = lib.ozaki_fastmm_estimate_extra_scratch_bytes_ctx
    est_fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int]
    est_fn.restype = ct.c_uint64

    rng = np.random.default_rng(705)
    n = 512
    with metal.MetalContext(profile="balanced") as ctx:
        for is_complex, s, tier1_cap in ((False, 16, "8"), (True, 18, "18")):
            a = _page_aligned_matrix(rng, (n, n), is_complex)
            b = _page_aligned_matrix(rng, (n, n), is_complex)
            c = _page_aligned_matrix(rng, (n, n), is_complex)
            z_flag = 1 if is_complex else 0

            # Level 0 (uncapped)
            monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
            monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
            est_l0 = int(est_fn(ctx._ptr, n, n, n, s, z_flag, fastmm.OZAKI_FASTMM_ALGO_AUTO))
            _, info_l0 = ctx.gemm_fastmm(a, b, C=c, s=s, algo="auto", return_info=True)
            assert est_l0 == info_l0["peak_scratch_bytes"]
            assert est_l0 > 0

            # Tier 1 / escalated cap
            monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", tier1_cap)
            est_t1 = int(est_fn(ctx._ptr, n, n, n, s, z_flag, fastmm.OZAKI_FASTMM_ALGO_AUTO))
            _, info_t1 = ctx.gemm_fastmm(a, b, C=c, s=s, algo="auto", return_info=True)
            assert est_t1 == info_t1["peak_scratch_bytes"]
            assert est_t1 > 0
            assert info_t1["total_workspace_bytes"] <= (int(tier1_cap) << 20)

            # Tier 2 explicit block dim
            monkeypatch.delenv("OZAKI_FASTMM_MEM_CAP_MB", raising=False)
            monkeypatch.setenv("OZAKI_FASTMM_BLOCK_DIM", "256")
            est_t2 = int(est_fn(ctx._ptr, n, n, n, s, z_flag, fastmm.OZAKI_FASTMM_ALGO_AUTO))
            _, info_t2 = ctx.gemm_fastmm(a, b, C=c, s=s, algo="auto", return_info=True)
            assert est_t2 == info_t2["peak_scratch_bytes"]
            assert est_t2 > 0

            # Tier 1C (1 MiB cap): AUTO delegates -> 0, explicit WINOGRAD infeasible -> 0 + rc=-2
            monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
            monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "1")
            est_1c = int(est_fn(ctx._ptr, n, n, n, s, z_flag, fastmm.OZAKI_FASTMM_ALGO_AUTO))
            _, info_1c = ctx.gemm_fastmm(a, b, C=c, s=s, algo="auto", return_info=True)
            assert est_1c == 0
            assert info_1c["peak_scratch_bytes"] == 0
            assert info_1c["tensor_rank"] == 0
            assert info_1c["total_workspace_bytes"] <= (1 << 20)

            est_oom = int(est_fn(ctx._ptr, n, n, n, s, z_flag, fastmm.OZAKI_FASTMM_ALGO_WINOGRAD))
            assert est_oom == 0
            with pytest.raises(RuntimeError, match=r"rc=-2"):
                ctx.gemm_fastmm(a, b, C=c, s=s, algo="winograd")


def test_p1a_tier1c_cross_pool_real_complex_sequential_and_concurrent(monkeypatch):
    try:
        lib = metal.metal_lib()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(str(exc))
    if not lib.ozaki_metal_is_available():
        pytest.skip("Metal unavailable")

    monkeypatch.delenv("OZAKI_FASTMM_BLOCK_DIM", raising=False)
    monkeypatch.setenv("OZAKI_FASTMM_MEM_CAP_MB", "1")

    n = 512
    cap = 1 << 20
    with metal.MetalContext(profile="balanced") as ctx:
        # Non-page-aligned (+1 offset) views matching cross-pool probe geometry
        da = np.ones((n, n + 1), dtype=np.float64)[:, 1:]
        db = np.ones((n, n + 1), dtype=np.float64)[:, 1:]
        dc = np.zeros((n, n + 1), dtype=np.float64)[:, 1:]
        za = np.ones((n, n + 1), dtype=np.complex128)[:, 1:]
        zb = np.ones((n, n + 1), dtype=np.complex128)[:, 1:]
        zc = np.zeros((n, n + 1), dtype=np.complex128)[:, 1:]

        # Sequential d -> z -> d -> z under 1 MiB cap
        for step in range(4):
            is_z = (step % 2) == 1
            if is_z:
                zc.fill(0.0 + 0.0j)
                _, info = ctx.gemm_fastmm(
                    za, zb, alpha=1.0 + 0.0j, beta=0.0 + 0.0j, C=zc, s=18,
                    algo="auto", return_info=True
                )
                assert np.all(zc == (float(n) + 0.0j))
                assert info["standard_slices_used"] == 36
            else:
                dc.fill(0.0)
                _, info = ctx.gemm_fastmm(
                    da, db, alpha=1.0, beta=0.0, C=dc, s=16,
                    algo="auto", return_info=True
                )
                assert np.all(dc == float(n))
                assert info["standard_slices_used"] == 16
            assert info["tensor_rank"] == 0
            assert 0 < info["total_workspace_bytes"] <= cap

        # Concurrent interleaved real + complex Tier 1C on the same MetalContext (deadlock-free)
        def worker(idx: int):
            is_z = (idx % 2) == 1
            dt = np.complex128 if is_z else np.float64
            a = np.ones((n, n), dtype=dt)
            b = np.ones((n, n), dtype=dt)
            c, info = ctx.gemm_fastmm(
                a, b, s=(18 if is_z else 16), algo="auto", return_info=True
            )
            assert np.all(c == (float(n) + 0.0j if is_z else float(n)))
            assert info["tensor_rank"] == 0
            assert 0 < info["total_workspace_bytes"] <= cap
            return info["total_workspace_bytes"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(worker, range(8)))
        assert len(results) == 8
        assert all(0 < b <= cap for b in results)
