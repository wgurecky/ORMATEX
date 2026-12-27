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
//! Taylor series methods for matrix-free exponential actions.
use faer::prelude::*;
use crate::ode_sys::DynRefExtendedLinOp;
use crate::matexp_traits::LinOpPhikvEvaluator;
use statrs::function::factorial;
use faer::matrix_free::LinOp;
use faer::dyn_stack::{MemBuffer, MemStack};
use crate::perflog;


/// Evaluates $\sum_{k} \varphi_k(h A) v_k$ using a Taylor series.
pub struct PhiEvalTaylor {
    /// maximum number of Taylor terms
    m: usize,
    /// convergence criteria of the Taylor polynomial
    tol: f64,
    /// maximum number of substeps
    max_substeps: usize
}


/// Taylor series phi function evaluator
impl PhiEvalTaylor {
    /// Create a Taylor series phi-function evaluator with substepping disabled.
    ///
    /// # Arguments
    ///
    /// * `m` - maximum number of Taylor terms, including the constant term
    /// * `tol` - polynomial approximation tolerance
    pub fn new(m: usize, tol: f64) -> Self {
        Self { m, tol, max_substeps: 0 }
    }

    /// Set the max number of substeps.
    ///
    /// # Arguments
    ///
    /// * `max_substeps` - number of substeps. 0 disables substepping
    pub fn set_max_substeps(&mut self, max_substeps: usize) {
        self.max_substeps = max_substeps;
    }

    /// Taylor series method to estimate the action of
    /// the matrix exponential on a vector.
    ///
    /// Computes the matrix exponential-vector product $\exp(\tau \tilde A) u$.
    ///
    /// # Arguments
    ///
    /// * `pm` - the output vector holding the polynomial approximation of
    ///    the matrix exponential-vector product.
    /// * `ext_a_lo` - the extended linear operator $\tilde A$
    /// * `tau` - scale of the substep applied to the extended operator
    /// * `u` - the rhs vector
    /// * `p` - highest phi-function order in the extended operator
    ///
    fn taylor_expmv(
        &self,
        mut pm: faer::MatMut<f64>,
        ext_a_lo: &dyn LinOp<f64>,
        tau: f64,
        u: MatRef<f64>,
        p: usize,
    ) {
        perflog!("PhiEvalTaylor.taylor_expmv");
        pm.copy_from(u);
        let norm_u = u.norm_l2();
        if norm_u == 0.0 {
            return;
        }

        let mut next = Mat::zeros(u.nrows(), u.ncols());
        let mut term = u.to_owned();

        let par = faer::get_global_parallelism();
        let mut mem_buf = MemBuffer::new(ext_a_lo.apply_scratch(u.ncols(), par));

        for j in 1..self.m {
            ext_a_lo.apply(next.as_mut(), term.as_ref(), par, MemStack::new(&mut mem_buf));
            term.copy_from(faer::Scale(tau / j as f64) * next.as_ref());
            pm += term.as_ref();

            let err_est = term.norm_l2();
            log::info!("tayl, {j}, {err_est:0.6e}");
            // All phi orders must contribute before checking the term size.
            if j >= p && err_est < self.tol * norm_u {
                break;
            }
        }
    }

    /// Applies the augmented exponential in equal substeps.
    ///
    /// # Arguments
    ///
    /// * `ext_a_dt` - the extended operator built using `vb`
    /// * `tau` - total scale applied to the extended operator
    /// * `vb` - vectors used to build the extended operator, unchanged and in order
    fn taylor_expmv_substep(
        &self,
        ext_a_dt: &DynRefExtendedLinOp,
        tau: f64,
        vb: &[MatRef<'_, f64>],
    ) -> Mat<f64> {
        let (mut w, n) = ext_a_dt.get_v(vb);
        if tau == 0.0 {
            return w.get(0..n, 0..1).to_owned();
        }
        let n_substeps = self.max_substeps.max(1);
        let tau_sub = tau / n_substeps as f64;
        let p = w.nrows() - n;
        let mut next = Mat::zeros(w.nrows(), w.ncols());

        for _ in 0..n_substeps {
            self.taylor_expmv(next.as_mut(), ext_a_dt, tau_sub, w.as_ref(), p);
            std::mem::swap(&mut w, &mut next);
        }
        w.get(0..n, 0..1).to_owned()
    }
}

impl LinOpPhikvEvaluator for PhiEvalTaylor {
    fn apply_phi_k_v(
        &mut self,
        ext_a_dt: &DynRefExtendedLinOp,
        tau: f64,
        vb: &[MatRef<'_, f64>],
        ks: &[usize],
        _par: faer::Par,
    ) -> Mat<f64> {
        perflog!("taylor.apply_phi_k_v");
        ext_a_dt.assert_orders(ks);
        self.taylor_expmv_substep(ext_a_dt, tau, vb)
    }

    fn apply_phi_k(
        &mut self,
        a_dt: &dyn LinOp<f64>,
        tau: f64,
        v: MatRef<f64>,
        k: usize,
        _par: faer::Par,
    ) -> Mat<f64> {
        perflog!("taylor.apply_phi_k");
        if tau == 0.0 {
            assert_eq!(v.shape(), (a_dt.nrows(), 1));
            assert_eq!(a_dt.nrows(), a_dt.ncols());
            return faer::Scale(1.0 / factorial::factorial(k as u64)) * v;
        }
        let vbk = [v];
        let ks = [k];
        let ext_a_dt = DynRefExtendedLinOp::new(tau, a_dt, &vbk, &ks);
        self.taylor_expmv_substep(&ext_a_dt, 1.0, &vbk)
    }
}


/// Compute the fixed-length Taylor series prefix and its final iterate.
///
/// # Arguments
///
/// * `a` - linear operator
/// * `tau` - scale applied to the entire operator
/// * `u` - rhs extended vector
/// * `p` - number of iterations
///
/// # Returns
///
/// Sum of first terms in the taylor series
/// and iteration vector, w as a tuple `(tay_pm, w)`.
///
pub fn taylor_prefix(
    a: &dyn LinOp<f64>,
    tau: f64,
    u: MatRef<f64>,
    p: usize,
) -> (Mat<f64>, Mat<f64>) {
    let par = faer::get_global_parallelism();
    let mut tay_pm = Mat::zeros(u.nrows(), u.ncols());
    let mut tmp = Mat::zeros(u.nrows(), u.ncols());
    let mut w = u.to_owned();
    let mut coeff = 1.0;
    let mut mem = MemBuffer::new(a.apply_scratch(u.ncols(), par));
    for j in 0..p {
        tay_pm += faer::Scale(coeff) * w.as_ref();
        a.apply(tmp.as_mut(), w.as_ref(), par, MemStack::new(&mut mem));
        w = faer::Scale(tau) * tmp.as_ref();
        coeff /= (j + 1) as f64;
    }
    (tay_pm, w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matexp_dense::pade::PadeExpm;
    use crate::matexp_traits::DensePhikvEvaluator;
    use faer::Par;

    #[test]
    fn mixed_orders_match_pade_with_and_without_substeps() {
        let a = faer::mat![[-2.0, 0.3], [0.0, -0.5]];
        let v0 = faer::mat![[2.0], [1.0]];
        let v2 = faer::mat![[1.0], [-3.0]];
        let vb = [v2.as_ref(), v0.as_ref()];
        let ks = [2, 0];
        let dt = 0.4;
        let extended = DynRefExtendedLinOp::new(dt, &a, &vb, &ks);
        let pade = PadeExpm::new(12);
        let mut eval = PhiEvalTaylor::new(40, 1e-13);
        for tau in [0.6_f64, 0.0] {
            let expected = pade.apply_phi_k(a.as_ref(), tau * dt, v0.as_ref(), 0, Par::Seq)
                + tau.powi(2) * pade.apply_phi_k(a.as_ref(), tau * dt, v2.as_ref(), 2, Par::Seq);
            for substeps in [0, 3] {
                eval.set_max_substeps(substeps);
                let actual = eval.apply_phi_k_v(&extended, tau, &vb, &ks, Par::Seq);
                assert!((actual - expected.as_ref()).norm_max() < 1e-11,
                    "tau={tau}, substeps={substeps}");
            }
        }
    }

    #[test]
    fn single_phi_matches_pade_without_order_weight() {
        let a_dt = faer::mat![[-0.6, 0.3], [0.0, -0.4]];
        let v = faer::mat![[2.0], [-1.0]];
        let pade = PadeExpm::new(12);
        let mut eval = PhiEvalTaylor::new(40, 1e-13);
        for k in [0, 2] {
            for tau in [0.6, 0.0] {
                let expected = pade.apply_phi_k(a_dt.as_ref(), tau, v.as_ref(), k, Par::Seq);
                let actual = eval.apply_phi_k(&a_dt, tau, v.as_ref(), k, Par::Seq);
                assert!((actual - expected).norm_max() < 1e-11, "tau={tau}, k={k}");
            }
        }
    }
}
