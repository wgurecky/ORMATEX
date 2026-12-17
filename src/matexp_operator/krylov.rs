/*
 * Copyright(c) 2026 UT-Battelle, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
use faer::prelude::*;
use faer::complex::{Complex64, ComplexFloat};
use faer::matrix_free::LinOp;
use faer::dyn_stack::{MemBuffer, MemStack};


/// Compute the augmenting term in the hybrid krylov-newton polynomial
/// with krylov subspace.
///
/// This compute nr (number of ritz values) number of terms in the interpolating
/// polynomial using dense Hessenberg-vector products.
///
/// Ref:
/// Caliari, M., Cassini, F. and Zivcovich, F. "BAMPHI: Matrix-free and
/// transpose-free action of linear combinations of phi-functions from
/// exponential integrators", J. Comput. Appl. Math. 423 (2023) 114973.
///
/// # Arguments
///
/// * `q` - orthonormal basis matrix from arnoldi
/// * `h` - hessenberg matrix from arnoldi
/// * `tau` - scale applied to the prepared Hessenberg matrix
/// * `tau_rho_re` - the scaled ritz values real component
/// * `tau_rho_im` - the scaled ritz values imag component
/// * `coeffs` - the divided differences.  Newton polynomial coeffs
/// * `scale` - Leja sequence scale
/// * `norm_u` - signed norm of the initial iteration vector relative to the first basis vector
/// * `p` - number of Taylor-prefix points
/// * `n_full` - extended vector length
///
pub fn krylov_poly_expmv(
    q: MatRef<f64>,
    h: MatRef<f64>,
    tau: f64,
    tau_rho_re: ColRef<f64>,
    tau_rho_im: ColRef<f64>,
    coeffs: ColRef<c64>,
    scale: f64,
    norm_u: f64,
    p: usize,
    n_full: usize,
) -> (usize, Mat<f64>, Mat<f64>)
{
    // number of ritz values available
    let n_r = h.nrows() - 1;
    println!("Interpolating at the ritz values. n_ritz: {n_r}");

    // convert to complex for interpolation at the ritz values
    // h already includes the scale used in spectrum preparation.
    let cmplx_h: Mat<c64> =
        faer::Mat::from_fn(h.nrows(), h.ncols(), |i, j| tau * c64::new(h[(i, j)], 0.0));

    let gamma = c64::new(scale, 0.0);
    let mut dr: Mat<c64> = Mat::zeros(h.nrows(), 1);
    dr[(0, 0)] = c64::new(1.0, 0.0);

    // compute the first n_r polynomial terms
    let mut pm = faer::Scale(coeffs[p]) * dr.as_ref();
    for r in p + 1..=p + n_r {
        log::info!(
            "kryl, {r}, {:0.8e} + {:0.8e}i, {:0.6e}, {:0.6e}",
            tau_rho_re[r - 1],
            tau_rho_im[r - 1],
            coeffs[r],
            0.
        );
        let z = c64::new(tau_rho_re[r - 1], tau_rho_im[r - 1]);
        dr = (cmplx_h.as_ref() * dr.as_ref() - faer::Scale(z) * dr.as_ref())
            / faer::Scale(gamma);
        pm += faer::Scale(coeffs[r]) * dr.as_ref();
    }

    // convert to reals and project back to full space.
    // Scale by the signed seed norm to project in the initial iteration direction.
    let pm_re = faer::Mat::from_fn(pm.nrows(), pm.ncols(), |i, j| pm[(i, j)].re);
    let dr_re = faer::Mat::from_fn(dr.nrows(), dr.ncols(), |i, j| dr[(i, j)].re);

    // q is (n, bdwn+1); pm_re/dr_re are (bdwn+1, 1) - shapes are compatible.
    // The projected result lives in pure-A space (n rows). Pad with zeros
    // so the returned vectors match the extended linop dimension expected
    // by pm and vm in complex_conj_leja_expmv.  Zero-padding is exact because
    // K^p = 0 means the nilpotent block contributes nothing.
    let n_q = q.nrows();
    let pr_proj = norm_u * q.as_ref() * pm_re.as_ref();
    let dr_proj = norm_u * q.as_ref() * dr_re.as_ref();

    let mut pr_full = faer::Mat::zeros(n_full, 1);
    pr_full.get_mut(0..n_q, ..).copy_from(pr_proj.as_ref());
    let mut dr_full = faer::Mat::zeros(n_full, 1);
    dr_full.get_mut(0..n_q, ..).copy_from(dr_proj.as_ref());

    (n_r, pr_full, dr_full)
}
