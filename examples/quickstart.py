#!/usr/bin/env python3
"""Run with python examples/quickstart.py after installing metal-ozaki-fp64."""

import numpy as np
import metal_ozaki as mo


def main():
    rng = np.random.default_rng(42)
    n = 128
    # Small dyadic inputs give exact reference products in binary64.
    a = rng.integers(-7, 8, size=(n, n)) / 16
    b = rng.integers(-7, 8, size=(n, n)) / 16
    c, info = mo.gemm(a, b, backend="metal", return_info=True)
    np.testing.assert_array_equal(c, a @ b)
    print("DGEMM", info["backend_name"], info["precision_name"], "s =", info["actual_s"])

    z = a + 1j * b
    gram, info = mo.zgemm(z, z, trans_b="H", backend="metal", return_info=True)
    np.testing.assert_array_equal(gram, z @ z.conj().T)
    print("ZGEMM", info["backend_name"], info["algo_name"], "s =", info["actual_s"])

    # Adding the identity makes the Hermitian Gram matrix positive definite.
    h = gram + np.eye(n)
    rhs = z[:, :4]
    x, info = mo.solve_mxp(h, rhs, sym_pos=True, return_info=True)
    np.testing.assert_allclose(h @ x, rhs, rtol=1e-12, atol=1e-13)
    print("Cholesky", "stage =", info["stage_used"], "HPL error =", info["final_hpl_err"])

    # Keep the right operand encoded across calls on the same context.
    with mo.default_context().prepare_b(b, backend="metal") as right:
        np.testing.assert_array_equal(right.gemm(a), c)
        np.testing.assert_array_equal(right.gemm(2 * a), 2 * c)
    mo.trim_workspace()


if __name__ == "__main__":
    main()
