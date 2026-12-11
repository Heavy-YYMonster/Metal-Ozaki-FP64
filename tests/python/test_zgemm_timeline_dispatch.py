"""Regression checks for the 2M timeline and operation-specific CPU dispatch."""

import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from metal_ozaki import _metal_profile as profile_abi
from metal_ozaki._lib import OZAKI_NO_TRANS, OZAKI_ROW_MAJOR, OZAKI_SCALE_ACCU, OZAKI_SCALE_FAST
from metal_ozaki.metal import MetalContext, metal_has_phase5_zgemm, metal_lib
from metal_ozaki.zgemm import Complex64, ZgemmInfo, ZgemmOptions


@pytest.fixture
def ctx():
    if not metal_has_phase5_zgemm():
        pytest.skip("Metal Phase 5 ZGEMM is unavailable")
    with MetalContext() as ctx:
        yield ctx


def test_dgemm_only_provider_uses_zgemm_capability(tmp_path):
    fixture = tmp_path / "dgemm_only.c"
    fixture.write_text("""
void cblas_dgemm(int order, int trans_a, int trans_b, int m, int n, int k,
                 double alpha, const double *a, int lda, const double *b, int ldb,
                 double beta, double *c, int ldc) {
    if (m == 1 && n == 1 && k == 1)
        *c = alpha * *a * *b + (beta == 0.0 ? 0.0 : beta * *c);
}
""")
    provider = tmp_path / "libopenblas_dgemm_only.dylib"
    subprocess.run(["clang", "-dynamiclib", str(fixture), "-o", str(provider)], check=True)
    # A fresh process ensures earlier test cases cannot pin another provider.
    env = dict(os.environ, OZAKI_OPENBLAS_DYLIB=str(provider), OZAKI_QUIET="1")
    for name in ("OZAKI_BACKEND", "OZAKI_AUTO_FALLBACK_CPU", "OZAKI_AUTO_MIN_FLOPS"):
        env.pop(name, None)
    wrapper_dir = Path(__file__).resolve().parents[2] / "wrappers" / "python"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(wrapper_dir), env.get("PYTHONPATH"))))
    probe = """
import os
import numpy as np
import pytest
from metal_ozaki._lib import load_lib
from metal_ozaki.metal import MetalContext, metal_has_phase5_zgemm

lib = load_lib()
if not lib.ozaki_cpu_openblas_available() == 1:
    raise AssertionError("fixture OpenBLAS provider is unavailable")
if not lib.ozaki_cpu_openblas_has_zgemm() == 0:
    raise AssertionError("DGEMM-only provider unexpectedly has ZGEMM")
if not lib.ozaki_cpu_resolve_auto_backend(0) == 4:
    raise AssertionError("DGEMM did not retain its OpenBLAS provider")
expected = 3 if lib.ozaki_cpu_accelerate_has_zgemm() else 2
if not lib.ozaki_cpu_resolve_auto_zgemm_backend() == expected:
    raise AssertionError("ZGEMM did not select an available provider")

if metal_has_phase5_zgemm():
    a = np.array([[2 + 1j]])
    b = np.array([[6 + 3j]])
    c = np.array([[-99 - 99j]])
    with MetalContext() as ctx:
        out, info = ctx.zgemm(a, b, return_info=True)
        if not (out[0, 0] == 9 + 12j and info["actual_backend"] == expected):
            raise AssertionError("ZGEMM AUTO result or provider is incorrect")
        out, info = ctx.zgemm(a, b, alpha=0, beta=2, C=c.copy(), return_info=True)
        if not (out[0, 0] == -198 - 198j and info["actual_backend"] == expected):
            raise AssertionError("ZGEMM alpha=0 result or provider is incorrect")
        with ctx.prepare_b_complex(b, algo="2m", backend="metal") as prepared:
            out, info = prepared.zgemm(a, backend="auto", return_info=True)
            if not (out[0, 0] == 9 + 12j and info["actual_backend"] == expected):
                raise AssertionError("prepared ZGEMM AUTO result or provider is incorrect")

        for pinned in ({"backend": "openblas"}, {"cpu_fallback": "openblas"}):
            with pytest.raises(RuntimeError, match="failed"):
                ctx.zgemm(a, b, C=c, **pinned)
            if not c[0, 0] == -99 - 99j:
                raise AssertionError("explicit unavailable provider wrote C")
        os.environ["OZAKI_AUTO_FALLBACK_CPU"] = "openblas"
        with pytest.raises(RuntimeError, match="failed"):
            ctx.zgemm(a, b, C=c)
        if not c[0, 0] == -99 - 99j:
            raise AssertionError("unavailable provider set by the environment wrote C")
"""
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)


def _check_isolated_gemm(profile):
    assert profile["gemm_wall_ms"] > 0
    events = profile["events"]
    gemm, crt = events[-2:]
    assert [gemm["stage"], crt["stage"]] == ["gemm_mod_u8", "crt"]
    assert all(event["end_ms"] > event["start_ms"] for event in (gemm, crt))
    assert profile["gemm_gpu_ms"] == profile["gemm_gpu_sum_ms"]
    if gemm["source"] == "gpu_command_buffer":
        assert profile["gemm_gpu_ms"] > 0
        assert profile["gemm_gpu_ms"] == pytest.approx(gemm["end_ms"] - gemm["start_ms"], abs=1e-6)
    else:
        assert gemm["source"] == "command_buffer_wall"
        assert profile["gemm_gpu_ms"] == 0
    if profile["gpu_timeline_comparable"]:
        assert profile["gpu_timestamps_available"]
        assert gemm["end_ms"] <= crt["start_ms"] + 1e-6


def _check_fused(profile, count):
    assert all(profile[name] == 0 for name in ("gemm_wall_ms", "gemm_gpu_ms", "gemm_gpu_sum_ms"))
    assert [event["stage"] for event in profile["events"]] == ["gpu_panel"] * count
    for event in profile["events"]:
        assert event["source"] in ("gpu_command_buffer", "command_buffer_wall")
        assert event["end_ms"] > event["start_ms"]


@pytest.mark.parametrize("scale_mode", [OZAKI_SCALE_FAST, OZAKI_SCALE_ACCU])
def test_2m_timelines_preserve_output(ctx, scale_mode):
    a = np.array([[2 + 1j, -1 - 2j]])
    b = np.array([[6 + 3j, 4 + 2j, 2 + 1j], [4 - 1j, 8 - 4j, 6 - 2j]])
    c0 = np.array([[3 - 4j, 2 - 1j, 5 + 6j]])
    opts = dict(algo="2m", backend="metal", scale_mode=scale_mode, beta=2, return_info=True)
    off, off_info = ctx.zgemm(a, b, C=c0.copy(), **opts)
    stages, stages_info = ctx.zgemm(a, b, C=c0.copy(), profile="stages", **opts)
    fused, fused_info = ctx.zgemm(a, b, C=c0.copy(), profile="fused", **opts)
    assert np.array_equal(stages.view(np.uint64), off.view(np.uint64))
    assert np.array_equal(fused.view(np.uint64), off.view(np.uint64))
    _check_fused(off_info["profile"], 0)
    _check_isolated_gemm(stages_info["profile"])
    events = stages_info["profile"]["events"]
    names = [event["stage"] for event in events]
    if scale_mode == OZAKI_SCALE_ACCU:
        assert names == ["scale", "encode_a", "encode_b", "gemm_mod_u8", "crt"]
        assert stages_info["profile"]["events"][0]["source"] == "cpu_wall"
    else:
        assert names[:3] == ["encode_a", "encode_b", "validate"]
    for event in events:
        if event["stage"] in ("scale", "validate"):
            assert (event["panel"], event["slot"]) == (-1, -1)
        if event["stage"] == "encode_b":
            assert event["rows"] == b.shape[1]
            assert event["rows_pad"] == stages_info["profile"]["tile_n"]
    _check_fused(fused_info["profile"], 2 if names.count("encode_a") > 1 else 1)


def test_2m_ambiguous_fast_retry_and_prepared_b_timeline(ctx):
    # The first modulus is 241. sqrt(floor(241/2)) puts FAST at a shift boundary.
    a = np.array([[complex(np.sqrt(120.0))]])
    b = np.array([[1.25 + 0.5j]])
    opts = dict(s=1, algo="2m", backend="metal", return_info=True)
    off, _ = ctx.zgemm(a, b, **opts)
    stages, info = ctx.zgemm(a, b, profile="stages", **opts)
    assert np.array_equal(stages.view(np.uint64), off.view(np.uint64))
    assert [event["stage"] for event in info["profile"]["events"]] == [
        "encode_a", "encode_b", "scale", "encode_a", "encode_b", "gemm_mod_u8", "crt"
    ]
    _check_isolated_gemm(info["profile"])
    fused, info = ctx.zgemm(a, b, profile="fused", **opts)
    assert np.array_equal(fused.view(np.uint64), off.view(np.uint64))
    _check_fused(info["profile"], 2)

    with ctx.prepare_b_complex(b, s=1, algo="2m", backend="metal") as prepared:
        cached, info = prepared.zgemm(a, profile="stages", return_info=True)
    assert np.array_equal(cached.view(np.uint64), off.view(np.uint64))
    assert [event["stage"] for event in info["profile"]["events"]] == [
        "encode_a", "scale", "encode_a", "gemm_mod_u8", "crt"
    ]
    _check_isolated_gemm(info["profile"])


def test_2m_timeline_counts_events_past_capacity(ctx):
    lib = metal_lib()
    opts = ZgemmOptions()
    lib.ozaki_zgemm_options_init(ct.byref(opts))
    opts.backend, opts.zgemm_algo, opts.collect_timeline = 1, 1, 1
    a, b, c = Complex64(2, 1), Complex64(6, 3), Complex64()
    events = (profile_abi.Event * 2)()
    events[1].stage = -12345
    info = ZgemmInfo()
    info.profile.events = events
    info.profile.event_capacity = 1
    rc = lib.ozaki_metal_zgemm_blas(
        ctx._require_open(), OZAKI_ROW_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 1, 1, 1,
        Complex64(1, 0), ct.byref(a), 1, ct.byref(b), 1, Complex64(), ct.byref(c), 1,
        ct.byref(opts), ct.byref(info),
    )
    assert rc == 0 and (c.re, c.im) == (9, 12)
    assert info.profile.event_capacity == 1
    assert info.profile.event_count >= 4
    assert profile_abi.STAGES[events[0].stage] == "encode_a"
    assert events[1].stage == -12345


def test_2m_stages_preserve_prewrite_nonfinite_behavior(ctx):
    a, b = np.array([[2 + 1j]]), np.array([[6 + 3j]])
    c = np.array([[complex(float("nan"), 42)]])
    original = c.view(np.uint64).copy()
    opts = dict(algo="2m", C=c, beta=1, profile="stages", return_info=True)
    with pytest.raises(RuntimeError, match="failed"):
        ctx.zgemm(a, b, backend="metal", **opts)
    assert np.array_equal(c.view(np.uint64), original)
    out, info = ctx.zgemm(a, b, auto_min_flops=1, cpu_fallback="cpu_neon", **opts)
    assert np.isnan(out[0, 0].real)
    assert info["fell_back_nonfinite"] and info["backend_name"] == "cpu_neon"
    assert info["profile"]["events"] == []


@pytest.mark.parametrize("prepared_b", (False, True))
def test_explicit_2m_failure_resets_profile(ctx, prepared_b):
    lib = metal_lib()
    opts = ZgemmOptions()
    lib.ozaki_zgemm_options_init(ct.byref(opts))
    opts.backend, opts.zgemm_algo, opts.collect_timeline = 1, 1, 1
    a, b, c = Complex64(float("nan"), 1), Complex64(6, 3), Complex64(-99, -99)
    events = (profile_abi.Event * 8)()
    info = ZgemmInfo()
    info.profile.events, info.profile.event_capacity = events, len(events)
    info.profile.event_count = 1
    args = (ctx._require_open(), OZAKI_ROW_MAJOR, OZAKI_NO_TRANS)
    tail = (Complex64(), ct.byref(c), 1, ct.byref(opts), ct.byref(info))
    if prepared_b:
        with ctx.prepare_b_complex(np.array([[6 + 3j]]), algo="2m", backend="metal") as prepared:
            rc = lib.ozaki_metal_zgemm_prepared_b(
                *args, 1, 1, 1, Complex64(1, 0), ct.byref(a), 1, prepared._require_open(), *tail,
            )
    else:
        rc = lib.ozaki_metal_zgemm_blas(
            *args, OZAKI_NO_TRANS, 1, 1, 1, Complex64(1, 0), ct.byref(a), 1, ct.byref(b), 1, *tail,
        )
    assert rc == -1
    assert (c.re, c.im) == (-99, -99)
    assert info.profile.event_count == 0
    assert info.profile.event_capacity == len(events)
    assert ct.addressof(info.profile.events.contents) == ct.addressof(events)


@pytest.mark.parametrize("prepared_b", (False, True))
@pytest.mark.parametrize("alpha,both_underflow,zero_bits", (
    (1, False, (1 << 63, 0)),
    (2, False, (1 << 63, 0)),
    (-2, False, (0, 0)),
    (2j, False, (0, 1 << 63)),
    (2 + 2j, False, (0, 0)),
    (2 - 2j, True, (1 << 63, 0)),
))
def test_4m_preserves_staged_zero_signs_after_underflow(ctx, prepared_b, alpha, both_underflow, zero_bits):
    # Each real subproduct is a midpoint between zero and the smallest subnormal.
    # 4M rounds them before combining, so its input to the alpha epilogue is (-0, +0).
    a = np.array([[complex(-2.0**-600, 2.0**-600)]])
    b = np.array([[complex(2.0**-475, 2.0**-475)]])
    if both_underflow:
        # The additional imaginary subproduct changes Q_im from +0 to -0.
        a = np.append(a, [[complex(0, 2.0**-600)]], axis=1)
        b = np.append(b, [[complex(-2.0**-474, 0)]], axis=0)
    c = np.array([[complex(float("nan"), float("nan"))]])
    if prepared_b:
        with ctx.prepare_b_complex(b, algo="4m", backend="metal", s=16) as prepared:
            out = prepared.zgemm(a, alpha=alpha, beta=-0.0, C=c)
    else:
        out = ctx.zgemm(a, b, alpha=alpha, beta=-0.0, C=c, algo="4m", backend="metal", s=16)
    assert tuple(out.view(np.uint64).ravel()) == zero_bits
