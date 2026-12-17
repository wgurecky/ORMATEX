"""
Test phi-functions
"""
import pytest
import numpy as np
import scipy as sp
import jax
import jax.numpy as jnp

from ormatex_py.ode_sys import MatrixLinOp
from ormatex_py.matexp_krylov import (
    phi_linop,
    kiops_fixedsteps,
    unrolled_krylovich,
)
from ormatex_py.matexp_phi import (
    f_phi_k,
    f_phi_k_ext,
    f_phi_k_sq,
    f_phi_k_appl,
    f_phis_appl,
    PhiEvaluator_PFD_Dense,
)

jax.config.update("jax_enable_x64", True)


def phiS(z, s):
    """Compute phi_s(Z) in double precision, reliably up to S=10 or so."""
    if s == 0:
        return np.exp(z)

    z = np.atleast_1d(z)
    shape = z.shape
    z = z.reshape(-1)
    phi_s_z = np.zeros_like(z, dtype=complex if np.iscomplexobj(z) else float)

    def tayl(z_sub, N, S):
        # Broadcast elements over powers 0 to N
        powers = np.arange(N + 1)
        z_mesh, p_mesh = np.meshgrid(z_sub, powers, indexing='ij')
        terms = (z_mesh ** p_mesh) / sp.special.factorial(powers + S)
        return np.sum(terms, axis=1)

    Is = np.abs(z) < 1
    if np.any(Is):
        # for |z| < 1, a 20+ degree Taylor approximation works well.
        phi_s_z[Is] = tayl(z[Is], 20 + s, s)

    not_Is = ~Is
    if np.any(not_Is):
        # for |z| > 1, there is no meaningful cancellation in exp(z) - T_{s-1}(z).
        phi_s_z[not_Is] = (np.exp(z[not_Is]) - tayl(z[not_Is], s - 1, 0)) / (z[not_Is] ** s)

    ret = phi_s_z.item() if shape == (1,) else phi_s_z.reshape(shape)
    return ret


# reference grid and known values of the phi function for k=0,1,2,3
ref_z = np.array([-2., -1.2, -0.4, 0.4, 1.2, 2.])
ref_phi = np.stack([phiS(ref_z, s=k) for k in range(4)])


def test_phi_0():
    """
    Computes phi_0(A) == exp(A)
    """
    # test a diagonal matrix with reference values
    d_z = jnp.diag(ref_z)
    jax_phi_0 = f_phi_k(d_z, k=0)
    assert jnp.allclose(jnp.diag(jax_phi_0), ref_phi[0,:])
    jax_phi_0 = f_phi_k_ext(d_z, k=0)
    assert jnp.allclose(jnp.diag(jax_phi_0), ref_phi[0,:])
    jax_phi_0 = f_phi_k_sq(d_z, k=0)
    assert jnp.allclose(jnp.diag(jax_phi_0), ref_phi[0,:])

    np.random.seed(42)
    for it in range(3):
        dim = 5*(it+1)
        np_test_a = np.random.randn(dim, dim)
        test_a = jnp.asarray(np_test_a, dtype=jnp.float64)
        # test against scipy expm
        np_phi_0 = jnp.asarray(sp.linalg.expm(np_test_a))
        jax_phi_0 = f_phi_k(test_a, k=0)
        assert jnp.allclose(np_phi_0, jax_phi_0)
        jax_phi_0_ext = f_phi_k_ext(test_a, k=0)
        assert jnp.allclose(np_phi_0, jax_phi_0_ext)
        jax_phi_0_sq = f_phi_k_sq(test_a, k=0)
        assert jnp.allclose(np_phi_0, jax_phi_0_sq)


def run_test_phi_k(k):
    # test a diagonal matrix with reference values
    if k < ref_phi.shape[0]:
        d_z = jnp.diag(ref_z)
        jax_phi_k = f_phi_k(d_z, k=k)
        assert jnp.allclose(jnp.diag(jax_phi_k), ref_phi[k,:])
        jax_phi_k = f_phi_k_ext(d_z, k=k)
        assert jnp.allclose(jnp.diag(jax_phi_k), ref_phi[k,:])
        jax_phi_k = f_phi_k_sq(d_z, k=k)
        assert jnp.allclose(jnp.diag(jax_phi_k), ref_phi[k,:])

    np.random.seed(42)
    for it in range(3):
        dim = 5*(it+1)
        np_test_a = np.random.randn(dim, dim)
        test_a = jnp.asarray(np_test_a, dtype=jnp.float64)

        # test against different impl.
        jax_phi_k = f_phi_k(test_a, k=k)
        jax_phi_k_ext = f_phi_k_ext(test_a, k=k)
        assert jnp.allclose(jax_phi_k, jax_phi_k_ext)
        jax_phi_k_sq = f_phi_k_sq(test_a, k=k)
        assert jnp.allclose(jax_phi_k_sq, jax_phi_k_ext)


def test_phi_1():
    """
    Computes phi_1(A)
    """
    run_test_phi_k(1)


def test_phi_k_seqential():
    """
    Computes phi_k(A) with k >= 2
    """
    for k in range(2, ref_phi.shape[0]):
        run_test_phi_k(k)


def test_phi_k_all():
    """
    test routines that compute phi_k(A) for all k < k_max
    """
    k_max = ref_phi.shape[0] - 1
    d_z = jnp.diag(ref_z)
    jax_phi_ks = f_phi_k_ext(d_z, k=k_max, return_all=True)
    diags = lambda z: jnp.einsum("kii -> ki", z)
    assert jnp.allclose(diags(jax_phi_ks), ref_phi)
    jax_phi_ks = f_phi_k_sq(d_z, k=k_max, return_all=True)
    jax.debug.print("{a}\n{b}", a=diags(jax_phi_ks), b=ref_phi)
    assert jnp.allclose(diags(jax_phi_ks), ref_phi)


@pytest.mark.parametrize(
    "phik_appl_args",
    [
        {"flip_extension": True},
        {"flip_extension": False},
    ]
)
def test_phi_k_appl(phik_appl_args):
    """
    Computes phi_k(A)b with k >= 0
    """
    for k in range(ref_phi.shape[0]):
        # test a diagonal matrix with reference values
        d_z = jnp.diag(ref_z)
        b = jnp.ones((ref_phi.shape[1],))
        jax_phi_k_b = f_phi_k_appl(d_z, b, k=k, **phik_appl_args)
        assert jnp.allclose(jax_phi_k_b, ref_phi[k,:])

        np.random.seed(42)
        for it in range(3):
            dim = 5*(it+1)
            np_test_a = np.random.randn(dim, dim)
            np_test_b = np.random.randn(dim, 1)
            test_a = jnp.asarray(np_test_a, dtype=jnp.float64)
            test_b = jnp.asarray(np_test_b, dtype=jnp.float64)

            # test against different impl.
            jax_phi_k = f_phi_k_sq(test_a, k=k)
            jax_phi_k_b = f_phi_k_appl(test_a, test_b, k=k, **phik_appl_args)
            assert jnp.allclose(jax_phi_k @ test_b, jax_phi_k_b)


@pytest.mark.parametrize(
    "phik_appl_args",
    [
        {"flip_extension": True},
        {"flip_extension": False},
    ]
)
def test_phi_k_appl_all(phik_appl_args):
    """
    Computes phi_k(A)b with k >= 0
    """
    # test a diagonal matrix with reference values
    k_max = ref_phi.shape[0] - 1
    d_z = jnp.diag(ref_z)
    b = jnp.ones((ref_phi.shape[1],))
    jax_phi_k_b = f_phi_k_appl(d_z, b, k=k_max, return_all=True, **phik_appl_args)
    assert jnp.allclose(jax_phi_k_b, ref_phi.T)

    np.random.seed(42)
    for it in range(3):
        dim = 5*(it+1)
        np_test_a = np.random.randn(dim, dim)
        np_test_b = np.random.randn(dim, 1)
        test_a = jnp.asarray(np_test_a, dtype=jnp.float64)
        test_b = jnp.asarray(np_test_b, dtype=jnp.float64)

        # test against different impl.
        jax_phi_ks = f_phi_k_sq(test_a, k=k_max, return_all=True)
        ref_phi_k_b = jnp.concatenate([phi_k @ test_b for phi_k in jax_phi_ks], axis=1)
        jax_phi_k_b = f_phi_k_appl(test_a, test_b, k=k_max, return_all=True, **phik_appl_args)
        assert jnp.allclose(ref_phi_k_b, jax_phi_k_b)


def test_phi_k_appl_pfd():
    """
    Test partial fraction decomposition calc of phi_k(A)b products
    """
    pfd_methods = ["cram_16", "pade_0_14", "pade_0_16"] \
                + [f"pade_{k}_{k}" for k in range(6, 16, 2)] \
                + [f"pade_{k-1}_{k}" for k in range(6, 16, 2)] \
                + [f"pade_{k-2}_{k}" for k in range(6, 16, 2)]
    # methods are included if they can pass the tolerance check
    # low order methods are excluded due to accuracy limits (which is to be expected)
    print(f"test PFD methods for: {pfd_methods}")
    close = {}
    d_z = jnp.diag(ref_z)
    b = jnp.ones((ref_phi.shape[1],))
    for pfd_method in pfd_methods:
        pfd_eval = PhiEvaluator_PFD_Dense(d_z, pfd_method)
        for k in range(ref_phi.shape[0]):
            # test a diagonal matrix with reference values
            phi_k_b = pfd_eval.apply(b, ks=jnp.asarray(k))
            # phi_k_b = f_phi_k_pfd(d_z, b, k=k, method=pfd_method)
            close[(pfd_method, k)] = bool(jnp.allclose(phi_k_b, ref_phi[k,:]))

            if not close[(pfd_method, k)]:
                jax.debug.print("{m} for phi_{k} failed with {error}", m=pfd_method, k=k, error=phi_k_b-ref_phi[k,:])

    assert all(close.values())


def test_phi_linop_0():
    """
    Computes phi_0(A*dt)*b
    via Krylov approx
    """
    # test a diagonal matrix with reference values
    d_z = np.diag(ref_z)
    d_z_lo = MatrixLinOp(jnp.asarray(d_z))
    b = jnp.ones((ref_z.shape[0],))
    jax_phi_0_b = phi_linop(
        d_z_lo, 1.0, b, k=0, max_krylov_dim=ref_z.shape[0], iom=100)
    assert jnp.allclose(jax_phi_0_b, ref_phi[0,:])

    np.random.seed(42)
    for it in range(10):
        dim = it+1
        np_test_a = np.random.randn(dim, dim)
        test_a = jnp.asarray(np_test_a, dtype=jnp.float64)
        b = jnp.ones((dim,))
        # test against the scipy expm
        np_phi_0 = jnp.asarray(sp.linalg.expm(np_test_a))
        test_a_lo = MatrixLinOp(test_a)
        # do not use iom in this test
        jax_phi_0_b = phi_linop(
                test_a_lo, 1.0, b, k=0, max_krylov_dim=dim, iom=100)
        ref_phi_0_b = np_phi_0 @ b
        assert jnp.allclose(ref_phi_0_b, jax_phi_0_b)


def test_phi_linop_1():
    """
    Computes phi_1(A*dt)*b
    via Krylov approx
    """
    # test a diagonal matrix with reference values
    d_z = np.diag(ref_z)
    d_z_lo = MatrixLinOp(jnp.asarray(d_z))
    b = jnp.ones((ref_z.shape[0],))
    jax_phi_1_b = phi_linop(
        d_z_lo, 1.0, b, k=1, max_krylov_dim=ref_z.shape[0], iom=100)
    assert jnp.allclose(jax_phi_1_b, ref_phi[1,:])


@pytest.mark.parametrize(
    "phis_algorithm",
    [
        kiops_fixedsteps,
        unrolled_krylovich,
        lambda a_lo, tau, B, max_krylov_dim, iom: f_phis_appl(a_lo.a, jnp.array(B).T),
        lambda a_lo, tau, B, max_krylov_dim, iom: f_phis_appl(a_lo.a, jnp.array(B).T, flip_extension=True),
    ]
)
def test_phis_linop(phis_algorithm):
    """
    Test that the Phis methods correctly compute
    linear combinations of phi-vector products against an analytical reference.
    """
    np.random.seed(42)
    # test a diagonal matrix with reference values
    d_z = np.diag(ref_z)
    d_z_lo = MatrixLinOp(jnp.asarray(d_z))
    b = jnp.ones((1, ref_phi.shape[1]))
    coeffs = np.random.randn(ref_phi.shape[0], 1)
    B = list(coeffs * b)
    jax_phi_B = phis_algorithm(
        d_z_lo,
        1.0,
        B,
        max_krylov_dim=ref_z.shape[0] + ref_phi.shape[0],
        iom=100,
    )
    ref_phi_B = (coeffs.T @ ref_phi).flatten()
    assert jnp.allclose(jax_phi_B, ref_phi_B)


def test_phi_kiops_fixedstep():
    """
    Test that the KIOPS method correctly computes
    linear combinations of phi-vector products:

    kiops_w = phi_0(dt*A)*0 + phi_1*(dt*A)*b1 + phi_2*(dt*A)*b2
    """
    # === small bateman test case for phipm
    n = 3
    np_test_a = np.array([
        [-1e-3, 1.e-1, 0.0],
        [   0.,-1.e-1, 1e1],
        [   0.,    0.,-1e1],
    ])
    test_a = jnp.asarray(np_test_a, dtype=jnp.float64)
    test_a_lo = MatrixLinOp(test_a)

    # arbitrary small vectors with vastly different magnitudes
    test_b0 = jnp.asarray(np.zeros(n))
    test_b1 = jnp.asarray(np.linspace(0.2, 3.4, n) * 1e-1)
    test_b2 = jnp.asarray(np.linspace(0.8, 4.0, n) * 1e-4)
    dt = 2.5

    base_phi_1_b1 = f_phi_k_ext(dt*test_a, 1) @ test_b1
    base_phi_2_b2 = f_phi_k_ext(dt*test_a, 2) @ test_b2
    base_phi_combo = base_phi_1_b1 + base_phi_2_b2

    # compute same thing using kiops/phipm method
    vb = [test_b0, test_b1, test_b2]
    phipm_phi_combo = kiops_fixedsteps(test_a_lo, dt, vb, max_krylov_dim=10, iom=10, n_steps=1)
    assert jnp.allclose(phipm_phi_combo, base_phi_combo, atol=1e-6)


def test_phi_krylovich():
    """
    Test that the Krylovich method correctly computes
    linear combinations of phi-vector products:

    krylovich_w = phi_0(dt*A)*0 + phi_1*(dt*A)*b1 + phi_2*(dt*A)*b2
    """
    # === small bateman test case for phipm
    n = 3
    np_test_a = np.array([
        [-1e-3, 1.e-1, 0.0],
        [   0.,-1.e-1, 1e1],
        [   0.,    0.,-1e1],
    ])
    test_a = jnp.asarray(np_test_a, dtype=jnp.float64)
    test_a_lo = MatrixLinOp(test_a)

    # arbitrary small vectors with vastly different magnitudes
    test_b1 = jnp.asarray(np.linspace(0.2, 3.4, n) * 1e-1)
    test_b2 = jnp.asarray(np.linspace(0.8, 4.0, n) * 1e-4)
    dt = 2.5

    base_phi_1_b1 = f_phi_k_ext(dt*test_a, 1) @ test_b1
    base_phi_2_b2 = f_phi_k_ext(dt*test_a, 2) @ test_b2
    base_phi_combo = base_phi_1_b1 + base_phi_2_b2

    # compute same thing using the unrolled Krylov(ich) method
    vb = [None, test_b1, test_b2]
    phipm_phi_combo = unrolled_krylovich(test_a_lo, dt, vb, max_krylov_dim=10, iom=10)
    assert jnp.allclose(phipm_phi_combo, base_phi_combo, atol=1e-6)


def test_phi_badmat_1():
    """
    Test phi function evaluation on an ill conditioned matrix
    """
    # create problematic matrix
    z = jnp.asarray([[-1.09184201e+01, 3.43078591e+02,-1.93289917e+00,-3.43070825e+02, -6.12955001e+01,-3.37517780e+02, 1.00000000e+00],
                    [ 6.86152544e+02,-1.41916547e+08, 7.99798095e+05, 1.41913333e+08, 2.53550186e+07 , 1.39616326e+08, 0.00000000e+00],
                    [ 0.00000000e+00, 9.70378373e+02,-1.41912046e+08, 8.00033415e+05, 1.39927532e+08 ,-2.11273868e+07, 0.00000000e+00],
                    [ 0.00000000e+00, 0.00000000e+00, 7.99305627e+05,-4.51157505e+03, -7.88129051e+05, 1.18992554e+05, 0.00000000e+00],
                    [ 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 9.98359818e-08, -4.53835201e-06, 8.26712619e-07, 0.00000000e+00],
                    [ 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 8.26605711e-07 ,-1.41445064e-07, 0.00000000e+00],
                    [ 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00 , 0.00000000e+00, 0.00000000e+00]])

    # expect our phi scaling and squaring impl to pass
    phi_0 = f_phi_k_sq(z, 0)
    phi_1 = f_phi_k_sq(z, 1)
    assert not jnp.isnan(jnp.sum(phi_0))
    assert not jnp.isnan(jnp.sum(phi_1))
    # check phi_1 = z^-1 (phi_0 - I)
    phi_0_calc = phi_1 @ z + jnp.eye(len(z))
    assert jnp.allclose(phi_0, phi_0_calc, rtol=1e-5, atol=1e-5)

    # expect jax expm to fail
    assert jnp.isnan(jnp.sum(jax.scipy.linalg.expm(z)))
