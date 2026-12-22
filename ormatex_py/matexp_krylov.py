##############################################################################
# Copyright© 2025 UT-Battelle, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
##############################################################################
r"""
Krylov methods to calculate :math:`\mathrm{exp}(A \delta t)v` and
:math:`\phi_k(A \delta t)v` with sparse A
"""
import jax
import numpy as np
from jax import numpy as jnp
import equinox as eqx
import math

# internal imports
from ormatex_py.ode_sys import LinOp, AugMatrixLinOp
from ormatex_py.arnoldi_jax import arnoldi_lop
from ormatex_py.matexp_phi import f_phi_k_appl, f_phi_k


def matexp_linop(a_lo: LinOp, dt: float, v0: jax.Array, max_krylov_dim: int, iom: int=100) -> jax.Array:
    """
    Computes exp(A*dt)*v where A is a sparse linop
    """
    return phi_linop(a_lo, dt, v0, k=0, max_krylov_dim=max_krylov_dim, iom=iom)


def phi_linop(a_lo: LinOp, dt: float, v0: jax.Array, k: int, max_krylov_dim: int, iom: int=100) -> jax.Array:
    """
    Computes phi_k(A*dt)*v where A is a sparse linop
    """

    norm_v0 = jnp.linalg.norm(v0, 2)
    if norm_v0 > 0:
        v = v0 / norm_v0
        (q, h) = arnoldi_lop(a_lo, dt, v, max_krylov_dim, iom)
        assert(h.shape[0] > 0)

        unit_vec = jnp.zeros((h.shape[0],))
        unit_vec = unit_vec.at[0].set(1.0)

        phi_k_e1 = f_phi_k_appl(h, unit_vec, k)

        phi_k_v0 = norm_v0 * (q @ phi_k_e1)
    else:
        # v0 is zero, thus phi_k_v as well
        phi_k_v0 = jnp.zeros_like(v0)

    #TODO: need a better logic for handling the tolerances/size of krylov_space

    return phi_k_v0


def kiops_fixedsteps(a_lo: LinOp, dt: float, vb: list[jax.Array], max_krylov_dim: int, iom: int=100, n_steps: int=1) -> jax.Array:
    r"""
    Method based roughly on simplified KIOPS with fixes stepsize
    and not Krylov adaptivity.  TODO: add adaptivity routines.
    This avoids the substepping procedure in phipm by computing
    the phi-vector products as:

    .. math::

        w(\tau) = \sum_{j=0}^p \tau^j \varphi_j(\tau A) b_j

        w(\tau) = \exp(\tau \tilde A)v

    with :math:`v = [b_0, e_1]^T` and

    .. math::

        \tilde A = [[A, B],[0, K]]

    where A = a_lo is NxN,
    B = vb[:0:-1] is Nxp,
    K = [[0, I_{p-1}],[0, 0]] is pxp,
    :math:`\tilde A` is N+p x N+p

    """
    p = len(vb) - 1
    # fixed stepsize
    tau_i = 1.0
    n = vb[0].shape[0]

    norms_vb = [jnp.linalg.norm(v, 2) for v in vb]
    norm_vb = max(norms_vb)

    if norm_vb > 0:
        # build B
        # [:0:-1] reverse view from -1 down to 1
        # normalize by the largest vector in vb
        b = jnp.stack(vb[:0:-1], axis=1) / norm_vb

        # build \tilde A
        k = jnp.eye(p, p, k=1)
        a_tilde_lo = AugMatrixLinOp(a_lo, dt, b, k)

        unit_vec = np.zeros(p)
        unit_vec[-1] = 1.0
        v = jnp.concat((vb[0] / norm_vb, jnp.asarray(unit_vec)))

        w = matexp_linop(a_tilde_lo, tau_i, v,
                         max_krylov_dim=max_krylov_dim, iom=iom)

        sum_phi_ks = norm_vb * w[0:n]
    else:
        # vb is zero, thus sum_phi_ks as well
        sum_phi_ks = jnp.zeros_like(vb[0])

    return sum_phi_ks


def unrolled_krylovich(
        a_lo: LinOp,
        dt: float,
        vb: list[jax.Array | None],
        max_krylov_dim: int,
        iom: int=100,
) -> jax.Array:
    r"""Method based roughly on the idea of BAMPHI with an unrolled
    Taylor approximation.
    Compute the phi-vector products as:

    .. math::

        w(\tau) = \sum_{j=0}^p \varphi_j(\Delta{t} A) b_j

        w(\tau) = \exp(\tilde A)v

    with :math:`v = [b_0, e_1]^T` and

    .. math::

        \tilde A = [[\Delta{t} A, B], [0, K]]

    where A = a_lo is NxN,
    B = vb[:0:-1] is Nxp,
    K = [[0, I_{p-1}],[0, 0]] is pxp,
    :math:`\tilde A` is N+p x N+p

    Instead of applying Krylov directly to the extended matrix :math:`\tilde A`,
    first do a (p-1)-th order Taylor of the extended matrix,
    write out and unroll this iteration, and then use Krylov on
    A for the remainder, expressed as a :math:`\varphi_j(\Delta{t} A)` function.
    """

    # helper function to convert the vb list of vectors and filter out None vectors,
    # treated as zero vectors, cannot be jitted due to list input
    def convert_vb(vb):
        non_none_vb = list(zip(*[(i, v) for (i, v) in enumerate(vb) if v is not None]))
        if not non_none_vb:
            msg = "right hand side list vb must contain at least one non-None vector."
            raise ValueError(msg)
        ks, vs_list = non_none_vb
        vs = jnp.stack(vs_list)
        zero_v = jnp.zeros_like(vs_list[0])
        return ks, vs, zero_v

    # jited helper function to expand the (p-1)-th order Taylor series of Atilde,
    # and unroll and eliminate all matvecs with zero right hand side (zero in the sense of None).
    @jax.jit(static_argnums=2)
    def build_taylor(a_lo, dt, ks, vs, zero_v):
        sum_phi_ks = zero_v

        itvec = zero_v
        it_counter = 0
        # this static loop will be unrolled and jit-compiled if the ks tuple changes
        for k in range(ks[0], ks[-1]+1):
            if k == ks[it_counter]:
                # add the rhs vector at the appropriate step
                itvec += vs[it_counter]
                it_counter += 1
            if it_counter < len(ks):
                # skip the last addition and matvec in the loop, only update itvec
                sum_phi_ks += itvec / math.factorial(k)
                itvec = dt * a_lo(itvec)

        return sum_phi_ks, itvec

    ks, vs, zero_v = convert_vb(vb)
    norms_vs = jnp.linalg.norm(vs, 2, axis=1)
    norm_vs = jnp.max(norms_vs)
    if norm_vs > 0:
        sum_phi_ks, itvec = build_taylor(a_lo, dt, ks, vs/norm_vs, zero_v)
        k_remain = ks[-1]
        # TODO: we could keep max_krylov_dim the same, to count the actual size of the
        #       orthogonal basis. We adjust it to count the number of matvects with Atilde.
        max_krylov_dim -= k_remain
        w = phi_linop(
            a_lo,
            dt,
            itvec,
            k=k_remain,
            max_krylov_dim=max_krylov_dim,
            iom=iom
        )
        sum_phi_ks = norm_vs * (sum_phi_ks + w)
    else:
        sum_phi_ks = zero_v
    return sum_phi_ks
