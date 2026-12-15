"""FP64 matrix multiplication and linear solvers for Apple Silicon.

Call gemm or solve directly to reuse a lazily created Metal context. Use
`with MetalContext() as ctx` for an independent lifetime and memory policy.
"""

from ._abi import (
    OZAKI_BACKEND_ACCELERATE, OZAKI_BACKEND_AUTO, OZAKI_BACKEND_CPU_NEON,
    OZAKI_BACKEND_CPU_SME_NEON, OZAKI_BACKEND_METAL, OZAKI_BACKEND_OPENBLAS,
    OZAKI_CHOL_GPU_DSYRK, OZAKI_COL_MAJOR, OZAKI_CONJ_TRANS, OZAKI_CRT_EXACT_INT,
    OZAKI_CRT_LIMB16, OZAKI_NO_TRANS, OZAKI_PRECISION_EMULATED_INT8,
    OZAKI_PRECISION_NATIVE_FP64, OZAKI_PRECISION_NONE, OZAKI_ROW_MAJOR,
    OZAKI_SCALE_ACCU, OZAKI_SCALE_FAST, OZAKI_TRANS, OZAKI_Z2M_MAX_MODULI,
    OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M, OZAKI_ZGEMM_ALGO_AUTO,
    doctor, lib,
)
from .linalg import (
    MetalContext, PreparedB, PreparedBComplex, cholesky, cholesky_solve,
    close_default_context, default_context, dgemm, gemm, gemm_batched, gemm_fastmm,
    lu_factor, lu_solve, metal_is_available, set_default_profile, solve, solve_mxp,
    trim_workspace, zcholesky, zgemm, zlu_factor, zsolve,
)

__version__ = "2.0.0"

__all__ = [
    "__version__", "MetalContext", "PreparedB", "PreparedBComplex",
    "close_default_context", "default_context", "set_default_profile", "trim_workspace",
    "gemm", "dgemm", "zgemm", "gemm_batched", "gemm_fastmm", "solve", "solve_mxp",
    "lu_factor", "lu_solve", "cholesky", "cholesky_solve", "zlu_factor", "zcholesky",
    "zsolve", "doctor", "lib", "metal_is_available",
] + [name for name in globals() if name.startswith("OZAKI_")]
