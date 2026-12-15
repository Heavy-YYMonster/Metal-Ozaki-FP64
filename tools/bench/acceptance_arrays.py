"""Array allocation and bitwise layout checks for benchmarks and tests."""

from __future__ import annotations

import hashlib
import math
import os

import numpy as np


def page_size() -> int:
    try:
        ps = int(os.sysconf("SC_PAGESIZE"))
        if ps > 0:
            return ps
    except (AttributeError, OSError, ValueError):
        pass
    return 16384


def alloc_page_aligned(shape: tuple[int, ...], dtype=np.float64, order: str = "C") -> np.ndarray:
    """Allocate a contiguous NumPy array aligned to the host VM page boundary for NoCopy."""
    if order not in ("C", "F"):
        raise ValueError(f"order must be 'C' or 'F', got {order!r}")
    dt = np.dtype(dtype)
    nelems = int(math.prod(shape))
    nbytes = nelems * dt.itemsize
    ps = page_size()
    if nbytes == 0:
        return np.empty(shape, dtype=dt, order=order)
    raw = np.empty(nbytes + ps, dtype=np.uint8)
    addr = int(raw.ctypes.data)
    offset = (-addr) % ps
    view = raw[offset : offset + nbytes]
    return np.ndarray(shape, dtype=dt, buffer=view, order=order)


def make_page_aligned_uniform(
    shape: tuple[int, int],
    rng: np.random.Generator,
    order: str = "C",
) -> np.ndarray:
    """Fill a page-aligned float64 matrix with U[-1, 1) values matching the paper inputs."""
    arr = alloc_page_aligned(shape, dtype=np.float64, order=order)
    # Generate in canonical row-major order so logical values match across C and F layouts.
    tmp = rng.random(shape, dtype=np.float64)
    tmp *= 2.0
    tmp -= 1.0
    np.copyto(arr, tmp)
    return arr


def sha256_canonical_f64(arr: np.ndarray) -> str:
    """Hash a 2D float64 matrix in canonical RowMajor (C-order) IEEE-754 bit representation."""
    canon = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(memoryview(canon).cast("B")).hexdigest()
