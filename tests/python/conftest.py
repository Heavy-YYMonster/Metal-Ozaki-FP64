"""Fixtures for the Python bindings."""

from types import SimpleNamespace

import pytest

import metal_ozaki as mo
from metal_ozaki import _abi


@pytest.fixture
def mock_native(monkeypatch):
    """Exercise real Python owners with a tiny, configurable native library."""
    mo.close_default_context()
    lifecycle = []
    library = SimpleNamespace(pointer=17)

    def create(*args):
        lifecycle.append("create")
        return library.pointer

    def context(ptr=17, *, profile=None):
        library.pointer = ptr or 17
        ctx = mo.MetalContext(profile=profile)
        if ptr is None:
            ctx.close()
        return ctx

    library.ozaki_metal_create_with_resource_profile = create
    library.ozaki_metal_destroy = lambda ptr: lifecycle.append("close")
    monkeypatch.setattr(_abi, "metal_lib", lambda: library)
    yield library, context, lifecycle
    mo.close_default_context()


@pytest.fixture(scope="module")
def metal_library():
    try:
        library = _abi.metal_lib()
    except OSError as exc:
        pytest.skip(str(exc))
    if not library.ozaki_metal_is_available():
        pytest.skip("Metal is unavailable")
    return library


@pytest.fixture(scope="module")
def ctx(metal_library):
    """Reuse compiled pipelines. Tests of cold starts and profiles create their own contexts."""
    with mo.MetalContext() as context:
        yield context


@pytest.fixture(scope="module")
def fastmm_ctx(ctx, metal_library):
    for symbol in ("ozaki_metal_dgemm_fastmm", "ozaki_metal_zgemm_2m_fastmm"):
        if not hasattr(metal_library, symbol):
            pytest.fail(f"Metal library missing {symbol}")
    return ctx
