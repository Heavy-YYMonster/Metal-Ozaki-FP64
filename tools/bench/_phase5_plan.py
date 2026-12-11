"""Phase 5 measurement plans shared by the runner and offline plotter."""

FULL_SPECTRUM_S_4096 = (12, 13, 14, 15, 16, 17, 18, 20, 22, 24)
FULL_SPECTRUM_S_8192 = (12, 14, 16, 18, 20)
QUICK_SPECTRUM_S_PRIMARY = (12, 14, 16, 18)
QUICK_SPECTRUM_S_ANCHOR = (14, 16)
SPECTRUM_POINT_LIMIT = 64

FULL_SOLVER_SIZES = (1024, 2048, 4096, 8192, 16384)
QUICK_SOLVER_SIZES = (512, 1024)

FULL_ENERGY_SHAPES = (4096, 8192)
QUICK_ENERGY_SHAPES = (1024,)
REQUIRED_ENERGY_WORKLOADS = ("metal_s14", "metal_s16", "cpu_accelerate")
OPTIONAL_ENERGY_WORKLOADS = ("cpu_openblas",)


def spectrum_shape_plan(quick: bool) -> dict[int, tuple[int, ...]]:
    if quick:
        return {256: QUICK_SPECTRUM_S_PRIMARY, 512: QUICK_SPECTRUM_S_ANCHOR}
    return {4096: FULL_SPECTRUM_S_4096, 8192: FULL_SPECTRUM_S_8192}


def spectrum_point_count(n: int) -> int:
    return min(SPECTRUM_POINT_LIMIT, n * n)


def solver_configs(*, has_openblas: bool, has_gpu_dsyrk: bool) -> dict[str, dict[str, dict]]:
    # Preserve the ordering used by the ABBA schedule. OpenBLAS configurations
    # need LP64 LAPACK, and GPU DSYRK configurations need the native entry point.
    plans = {
        "lu": (
            ("lu_lookahead_openblas", "openblas", "metal", {"lookahead": True}),
            ("lu_lookahead_accel", "accelerate", "metal", {"lookahead": True}),
            ("lu_native_openblas", "openblas", "openblas", {"lookahead": False}),
            ("lu_native_accelerate", "accelerate", "accelerate", {"lookahead": False}),
        ),
        "cholesky": (
            ("chol_gpu_dsyrk_openblas", "openblas", "metal", {"chol_mode": "gpu_dsyrk"}),
            ("chol_gpu_dsyrk_accel", "accelerate", "metal", {"chol_mode": "gpu_dsyrk"}),
            ("chol_blocked_syrk_openblas", "openblas", "metal", {"chol_mode": "blocked_syrk"}),
            ("chol_blocked_syrk_accel", "accelerate", "metal", {"chol_mode": "blocked_syrk"}),
            ("chol_native_openblas", "openblas", "openblas", {"chol_mode": "blocked_syrk"}),
            ("chol_native_accelerate", "accelerate", "accelerate", {"chol_mode": "blocked_syrk"}),
        ),
    }
    return {
        family: {
            name: {"panel_backend": panel, "trailing_backend": trailing, "page_align": True, **options}
            for name, panel, trailing, options in configs
            if (has_openblas or panel != "openblas")
            and (has_gpu_dsyrk or options.get("chol_mode") != "gpu_dsyrk")
        }
        for family, configs in plans.items()
    }
