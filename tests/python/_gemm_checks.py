"""Cross-check DGEMM and ZGEMM results independently of the wrapper's validators."""

import numpy as np
import pytest

from metal_ozaki import _abi as abi


def check_bits(actual, expected):
    """Check shape and binary64 payloads, including signed zeros, NaNs and both complex lanes."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        pytest.fail(f"Expected {expected.shape} {expected.dtype}, got {actual.shape} {actual.dtype}")
    # A complex array in column-major order needs a contiguous last axis for the view.
    got = np.ascontiguousarray(actual).view(np.uint64)
    ref = np.ascontiguousarray(expected).view(np.uint64)
    np.testing.assert_array_equal(got, ref, strict=True)


def check_nonfinite(ctx, a, b, c0, *, alpha, beta, **options):
    """Force the same nonfinite input through METAL rejection and AUTO CPU recovery."""
    guarded = c0.copy(order="K")
    with pytest.raises(RuntimeError):
        ctx.gemm(a, b, alpha=alpha, beta=beta, C=guarded, backend="metal", **options)
    check_bits(guarded, c0)

    result = c0.copy(order="K")
    _, info = ctx.gemm(a, b, alpha=alpha, beta=beta, C=result, backend="auto",
                       auto_min_flops=1, return_info=True, **options)
    cpu = (abi.OZAKI_BACKEND_CPU_NEON, abi.OZAKI_BACKEND_ACCELERATE, abi.OZAKI_BACKEND_OPENBLAS)
    if (info["fell_back_nonfinite"] is not True or info["actual_backend"] not in cpu
            or info["precision_semantics"] != abi.OZAKI_PRECISION_NATIVE_FP64):
        pytest.fail(f"Expected nonfinite CPU fallback with native FP64, got {info}")

    with np.errstate(invalid="ignore", over="ignore"):
        # Like BLAS, do not inspect inactive inputs, even when they contain NaNs.
        expected = alpha * (a @ b) if alpha != 0.0 and a.shape[1] else np.zeros_like(c0)
        if beta != 0.0:
            expected += beta * c0
    if np.all(np.isfinite(result)):
        pytest.fail("AUTO lost the nonfinite input")
    for mask in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(mask(result), mask(expected), err_msg=mask.__name__)
    finite = np.isfinite(expected)
    np.testing.assert_allclose(result[finite], expected[finite], rtol=1e-12, atol=1e-12)


def check_background_workspace(performance, background, *, limit):
    """Both scalar types must split into four panels and retain the complete timeline."""
    if (performance["panel_count"] != 1 or background["panel_rows"] != 2048
            or background["panel_count"] != 4):
        pytest.fail(f"Expected unblocked performance and 2048-row background panels, got "
                    f"{performance['panel_count']} vs {background['panel_count']} x {background['panel_rows']}")
    total = background["events_total"]
    if background["events_truncated"] is not False or total < 8 or len(background["events"]) != total:
        pytest.fail(f"Missing background events in {background}")
    if not background["workspace_bytes"] < performance["workspace_bytes"] * limit:
        pytest.fail(f"Background used {background['workspace_bytes']} bytes, expected below "
                    f"{limit:.0%} of {performance['workspace_bytes']}")
