"""
Test the rust python ORMATEX bindings
"""
import numpy as np
import pytest
import jax
from jax import numpy as jnp
from ormatex_py.integrate_wrapper import integrate
from ormatex_py.ode_sys import MatrixLinOp
from ormatex_py.arnoldi_jax import arnoldi_lop
from ormatex_py.progression.lotka_volterra import LotkaVolterra
jax.config.update("jax_enable_x64", True)

try:
    from ormatex_py.ormatex import PySysWrapped, arnoldi_rs, integrate_wrapper_rs
    HAS_ORMATEX_RUST = True
except ImportError:
    HAS_ORMATEX_RUST = False


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
@pytest.mark.parametrize("method,nsteps,scale", [("bdf2", 2, 22/35), ("cn", 1, 7/9)])
@pytest.mark.parametrize("solver_options", [
    {},
    {"lin_solver": "gmres", "tol_lin_abs": 1e-10, "tol_lin_rel": 0.0},
    {"lin_solver": "BiCGSTAB", "tol_lin_abs": 0.0, "tol_lin_rel": 1e-10},
])
def test_implicit_rs_linear_solve(method, nsteps, scale, solver_options, capfd):
    """Exercise the square Python Jacobian through both implicit steppers."""
    class Decay:
        def frhs(self, t, x):
            return -x.ravel()

        def fjac(self, t, x):
            return self

        def dim(self):
            return 2

        def matvec_npcompat(self, v):
            return -v

    x = np.array([[1.0], [2.0]])
    states, times = integrate_wrapper_rs(PySysWrapped(Decay()), x, 0.0, 0.25, nsteps,
                                        method=method, print_stats=True, **solver_options)
    assert times[-1] == 0.25 * nsteps
    np.testing.assert_allclose(states[-1], scale * x)
    summary = capfd.readouterr().out
    assert "Implicit solver statistics" in summary
    assert f"{nsteps} attempted, {nsteps} accepted, 0 failed" in summary


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
@pytest.mark.parametrize("options", [
    {"tol_lin_abs": -1.0},
    {"tol_lin_rel": -1.0},
    {"tol_lin_abs": np.inf},
    {"tol_lin_rel": np.nan},
    {"tol_lin_abs": 0.0, "tol_lin_rel": 0.0},
    {"tol_lin": 0.0},
])
def test_implicit_rs_rejects_invalid_linear_tolerances(options):
    with pytest.raises(ValueError, match="linear tolerances"):
        integrate_wrapper_rs(PySysWrapped(object()), np.ones((2, 1)), 0.0, 0.25, 1,
                             method="bdf1", **options)


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
def test_implicit_rs_high_level_solver_options():
    # Exercise an SDIRK method previously missing from the Python method list.
    sys = LotkaVolterra()
    y0 = jnp.array([0.1, 0.2])
    default = integrate(sys, y0, 0.0, 0.05, 2, "sdirk22_rs", tol_lin=1e-10)
    alternate = integrate(sys, y0, 0.0, 0.05, 2, "sdirk22_rs", lin_solver="bicgstab",
                          tol_lin_abs=1e-12, tol_lin_rel=1e-10, tol_lin=-1.0)
    np.testing.assert_allclose(alternate.y, default.y, rtol=1e-8, atol=1e-12)


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
def test_implicit_rs_rejects_unknown_linear_solver():
    with pytest.raises(ValueError, match="unsupported implicit linear solver"):
        integrate_wrapper_rs(PySysWrapped(object()), np.ones((2, 1)), 0.0, 0.25, 1,
                             method="bdf1", lin_solver="unknown")


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
def test_arnoldi_rs():
    """
    Test the rust based arnoldi impl
    """
    np.random.seed(42)
    # generate a random matrix
    d = 5
    a = np.random.normal(0, 1., size=(d, d))
    a_lo = MatrixLinOp(a)
    b = np.random.normal(0, 1., size=(d, 1))

    # run jax arnoldi
    iom = 1000
    q_py, h_py = arnoldi_lop(a_lo, 1.0, b, 1000, iom)

    # run rust arnoldi
    dt = 1.0
    q_rs, h_rs, bkdwn_rs = arnoldi_rs(a_lo, dt, b, 1000, iom)

    # check ortho
    # ensure orthonormal Q: Q^T*Q = I
    assert np.allclose(q_rs.T @ q_rs, np.eye(d))
    # ensure Q^T*A*Q = H
    assert np.allclose(dt * (q_rs.T @ a @ q_rs), h_rs)

    # check result against jax python impl for same matrix
    assert np.allclose(q_rs, q_py)
    assert np.allclose(h_rs, h_py)

    # incomplete ortho check
    iom = 2
    q_py, h_py = arnoldi_lop(a_lo, 1.0, b, 8, iom)
    q_rs, h_rs, bkdwn_rs = arnoldi_rs(a_lo, dt, b, 8, iom)

    # check result against jax python impl for same matrix
    assert np.allclose(q_rs, q_py)
    assert np.allclose(h_rs, h_py)


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
def test_integrate_rs_krylov_max_substeps():
    """
    Krylov substepping (max_substeps) passed through the rust bindings agrees
    with the unsubstepped solution.
    """
    sys = LotkaVolterra()
    y0 = jnp.array([0.1, 0.2])
    kwargs = dict(phi_method="krylov", tol=1e-12, max_krylov_dim=20, iom=20)
    res0 = integrate(sys, y0, 0.0, 0.05, 20, "epi2_rs", **kwargs)
    for max_substeps in [2, 4]:
        res = integrate(sys, y0, 0.0, 0.05, 20, "epi2_rs",
                        max_substeps=max_substeps, **kwargs)
        assert np.allclose(np.asarray(res.y), np.asarray(res0.y), atol=1e-9)


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
def test_integrate_rs_krylov_rejects_zero_iom():
    """
    The incomplete orthogonalization depth must be at least 1.
    """
    sys = LotkaVolterra()
    y0 = jnp.array([0.1, 0.2])
    with pytest.raises(ValueError):
        integrate(sys, y0, 0.0, 0.05, 2, "epi2_rs", phi_method="krylov", iom=0)


@pytest.mark.skipif(not HAS_ORMATEX_RUST, reason="rust ormatex bindings not built")
def test_dense_prepare_and_reordered_orders():
    from ormatex_py.ormatex import DensePhikvEvalRs

    a = np.diag([-1.0, -2.0])
    v = np.array([[1.0], [2.0]])
    w = np.array([[3.0], [4.0]])
    evaluator = DensePhikvEvalRs("cram", 16)
    expected = evaluator.eval_phik(a, 0.4, v, 2) + evaluator.eval_phik(a, 0.4, w, 0)
    evaluator.prepare(a, 0.4, v, 2)
    actual = evaluator.eval_phik_v(a, 0.4, [v, w], [2, 0])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
