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
//! Partial fraction decomposition (PFD) for real sparse or matrix-free operators.
//!
//! For each upper-half-plane pole, solve the original-size complex system
//! $$ (\tau h A - \theta_i I)x_i = 2\alpha_i \sum_j (\tau/\theta_i)^{k_j} v_j. $$
//! Adding the real parts of the solutions and the offset for every order-zero
//! term gives the action of the extended exponential. Combining the forcing
//! vectors first costs just one solve per pole, independent of the orders.
//! See [`crate::matexp_dense::pfd`] for the rational approximations.

use crate::linear_solver::{
    GmresSolver, LinearSolveKind, LinearSolveStats, LinearSolver, LinearSolverOptions,
    LinearSystemWop, WopCoeffs,
};
use crate::matexp_dense::pfd::{cram_poles_weights, parabolic_poles_weights};
use crate::matexp_traits::LinOpPhikvEvaluator;
use crate::ode_sys::{DynRefExtendedLinOp, StepError};
use crate::{perfcount, perflog};
use faer::Par;
use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::{temp_mat_scratch, temp_mat_zeroed};
use faer::mat::AsMatMut;
use faer::matrix_free::LinOp;
use faer::prelude::*;
use reborrow::ReborrowMut;

/// Complex `scale * A + gamma * I` using only real applications of `A`.
#[derive(Debug)]
pub struct ComplexShiftedLinOp<'a> {
    inner: &'a dyn LinOp<f64>,
    scale: f64,
    gamma: c64,
}

impl<'a> ComplexShiftedLinOp<'a> {
    /// Wrap a real square operator without assembling a complex matrix.
    pub fn new(inner: &'a dyn LinOp<f64>, scale: f64, gamma: c64) -> Self {
        assert_eq!(inner.nrows(), inner.ncols());
        Self {
            inner,
            scale,
            gamma,
        }
    }

    /// Signed coefficients passed to the solver and its preconditioner.
    pub fn wop_coeffs(&self) -> WopCoeffs<c64> {
        WopCoeffs {
            mass: self.gamma,
            jacobian: c64::new(self.scale, 0.0),
        }
    }

    fn apply_shifted(
        &self,
        mut out: MatMut<c64>,
        rhs: MatRef<c64>,
        gamma: c64,
        par: Par,
        stack: &mut MemStack,
    ) {
        faer::zip!(&mut out, rhs).for_each(|faer::unzip!(y, x)| *y = gamma * *x);
        if self.scale == 0.0 {
            return;
        }
        let (n, m) = rhs.shape();
        let (mut input, stack) = temp_mat_zeroed::<f64, _, _>(n, m, stack);
        let (mut product, stack) = temp_mat_zeroed::<f64, _, _>(n, m, stack);
        let mut input = input.as_mat_mut();
        let mut product = product.as_mat_mut();
        for imaginary in [false, true] {
            let mut nonzero = false;
            faer::zip!(input.rb_mut(), rhs).for_each(|faer::unzip!(part, z)| {
                *part = if imaginary { z.im } else { z.re };
                nonzero |= *part != 0.0;
            });
            // In particular, don't pass a zero direction to a finite-difference JVP.
            if !nonzero {
                continue;
            }
            self.inner
                .apply(product.rb_mut(), input.as_ref(), par, stack);
            faer::zip!(out.rb_mut(), product.as_ref()).for_each(|faer::unzip!(y, p)| {
                let part = if imaginary { &mut y.im } else { &mut y.re };
                *part += self.scale * *p;
            });
        }
    }
}

impl LinOp<c64> for ComplexShiftedLinOp<'_> {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    fn apply_scratch(&self, cols: usize, par: Par) -> StackReq {
        let tmp = temp_mat_scratch::<f64>(self.nrows(), cols);
        tmp.and(tmp).and(self.inner.apply_scratch(cols, par))
    }

    fn apply(&self, out: MatMut<c64>, rhs: MatRef<c64>, par: Par, stack: &mut MemStack) {
        self.apply_shifted(out, rhs, self.gamma, par, stack);
    }

    fn conj_apply(&self, out: MatMut<c64>, rhs: MatRef<c64>, par: Par, stack: &mut MemStack) {
        self.apply_shifted(out, rhs, self.gamma.conj(), par, stack);
    }
}

/// Operator exponential and phi-function products using complex shifted solves.
/// Poles are processed sequentially by one stateful solver, which can borrow
/// problem data for `'a`. Use the fallible `try_apply_*` methods to handle
/// solver errors. The infallible trait methods panic on failure.
/// The linear backend controls parallelism; the built-in solvers use Faer's
/// global parallelism. The default GMRES budget is 300 iterations per pole,
/// with `rtol = 1e-12` and `atol = 0`.
///
/// ```
/// use ormatex::matexp_operator::pfd::PhiEvalPfd;
/// use ormatex::matexp_traits::LinOpPhikvEvaluator;
/// use ormatex::ode_utils::bateman_sys_jac;
///
/// let a = bateman_sys_jac();
/// let v = faer::mat![[0.0], [0.0], [1.0]];
/// let mut pfd = PhiEvalPfd::cram(16);
/// let y = pfd.try_apply_phi_k(&a, 5.0, v.as_ref(), 0, faer::Par::Seq)?;
/// assert!((y[(2, 0)] - (-0.5_f64).exp()).abs() < 1e-11);
/// # Ok::<(), ormatex::ode_sys::StepError>(())
/// ```
pub struct PhiEvalPfd<'a> {
    theta: Mat<c64>,
    alpha: Mat<c64>,
    offset: f64,
    solver: Box<dyn LinearSolver<'a, c64> + 'a>,
    options: LinearSolverOptions,
    observer: Option<Box<dyn FnMut(usize, LinearSolveStats) + 'a>>,
}

impl<'a> PhiEvalPfd<'a> {
    /// CRAM of order 8, 12 or 16 for spectra near the negative real axis.
    pub fn cram(order: usize) -> Self {
        Self::new(cram_poles_weights(order))
    }

    /// Parabolic contour with a positive, even number of quadrature points.
    pub fn parabolic(order: usize) -> Self {
        Self::new(parabolic_poles_weights(order))
    }

    fn new((theta, alpha, offset): (Mat<c64>, Mat<c64>, c64)) -> Self {
        Self {
            theta,
            alpha,
            offset: offset.re,
            solver: Box::new(GmresSolver::default()),
            options: LinearSolverOptions {
                rtol: 1e-12,
                atol: 0.0,
                max_iters: 300,
            },
            observer: None,
        }
    }

    /// Number of distinct complex systems per nonzero vector product.
    pub fn num_poles(&self) -> usize {
        self.theta.nrows()
    }

    /// Replace the default unpreconditioned GMRES backend. Attach a right
    /// preconditioner to the solver using [`GmresSolver::with_precond`].
    pub fn with_lin_solver(mut self, solver: impl LinearSolver<'a, c64> + 'a) -> Self {
        self.solver = Box::new(solver);
        self
    }

    /// Tolerances and iteration budget for each pole, not the total PFD error.
    pub fn with_linear_options(mut self, options: LinearSolverOptions) -> Self {
        self.options = options;
        self
    }

    /// Observe each successful solve (zero-based pole index and actual statistics).
    pub fn with_solve_observer(
        mut self,
        observer: impl FnMut(usize, LinearSolveStats) + 'a,
    ) -> Self {
        self.observer = Some(Box::new(observer));
        self
    }

    // `h` scales only A; `tau` scales the whole augmented operator.
    fn evaluate(
        &mut self,
        a: &dyn LinOp<f64>,
        h: f64,
        tau: f64,
        vb: &[MatRef<'_, f64>],
        ks: &[usize],
        linearization: Option<(f64, MatRef<'_, f64>)>,
    ) -> Result<Mat<f64>, StepError> {
        perflog!("pfd.evaluate");
        let invalid = |msg: &str| StepError {
            error_code: 5,
            msg: msg.into(),
        };
        self.options.validate().map_err(invalid)?;
        let n = a.nrows();
        let dt = h * tau;
        if !dt.is_finite() || n != a.ncols() || vb.is_empty() || vb.len() != ks.len() {
            return Err(invalid(
                "PFD requires a finite scale, square operator and one order per vector",
            ));
        }
        let cols = vb[0].ncols();
        if vb
            .iter()
            .any(|v| v.shape() != (n, cols) || !v.is_all_finite())
        {
            return Err(invalid("PFD requires matching finite vectors"));
        }
        let mut out = Mat::<f64>::zeros(n, cols);
        for (&v, &k) in vb.iter().zip(ks) {
            if dt == 0.0 {
                // phi_k(0) = 1/k!, including phi_0(0) = 1.
                let weight =
                    num_traits::pow(tau, k) / statrs::function::factorial::factorial(k as u64);
                out += weight * v;
            } else if k == 0 {
                out += self.offset * v;
            }
        }
        if dt == 0.0 || n == 0 || cols == 0 {
            if !out.is_all_finite() {
                return Err(invalid("non-finite PFD result at zero scale"));
            }
            return Ok(out);
        }

        let (t, x) =
            linearization.unwrap_or_else(|| (0.0, MatRef::from_column_major_slice(&[], n, 0)));
        let mut rhs = Mat::<c64>::zeros(n, 1);
        let mut solution = Mat::<c64>::zeros(n, 1);
        for i in 0..self.num_poles() {
            let theta = self.theta[(i, 0)];
            let wop = ComplexShiftedLinOp::new(a, dt, -theta);
            let wop_sys = LinearSystemWop {
                wop: &wop,
                t,
                x,
                wop_coeffs: wop.wop_coeffs(),
                kind: LinearSolveKind::Pfd { pole_index: i },
            };
            for col in 0..cols {
                rhs.fill(c64::ZERO);
                for (&v, &k) in vb.iter().zip(ks) {
                    let weight = 2.0 * self.alpha[(i, 0)] * num_traits::pow(tau / theta, k);
                    faer::zip!(rhs.col_mut(0), v.col(col))
                        .for_each(|faer::unzip!(b, v)| *b += weight * *v);
                }
                if !rhs.is_all_finite() {
                    return Err(invalid("non-finite PFD right-hand side"));
                }
                if rhs.col(0).iter().all(|z| *z == c64::ZERO) {
                    continue;
                }
                let stats = perflog!("pfd.linear_solve", {
                    wop_sys.solve_checked(
                        self.solver.as_mut(),
                        rhs.as_ref(),
                        solution.as_mut(),
                        &self.options,
                    )
                })
                .map_err(|mut err| {
                    err.msg = format!("PFD pole {i} ({theta}): {err}");
                    err
                })?;
                perfcount!("pfd.linear_iterations", stats.iterations as u64);
                if let Some(observer) = &mut self.observer {
                    observer(i, stats);
                }
                faer::zip!(out.col_mut(col), solution.col(0))
                    .for_each(|faer::unzip!(y, z)| *y += z.re);
            }
        }
        if !out.is_all_finite() {
            return Err(StepError {
                error_code: 6,
                msg: "non-finite PFD result".into(),
            });
        }
        Ok(out)
    }
}

impl LinOpPhikvEvaluator for PhiEvalPfd<'_> {
    fn try_apply_phi_k_v(
        &mut self,
        ext: &DynRefExtendedLinOp,
        tau: f64,
        vb: &[MatRef<'_, f64>],
        ks: &[usize],
        _: Par,
    ) -> Result<Mat<f64>, StepError> {
        if ext.orders() != ks || vb.iter().any(|v| v.ncols() != 1) {
            return Err(StepError {
                error_code: 5,
                msg: "PFD vectors or orders differ from the extended operator".into(),
            });
        }
        self.evaluate(ext.inner_lop(), ext.dt, tau, vb, ks, ext.linearization())
    }

    fn try_apply_phi_k(
        &mut self,
        a: &dyn LinOp<f64>,
        tau: f64,
        v: MatRef<f64>,
        k: usize,
        _: Par,
    ) -> Result<Mat<f64>, StepError> {
        self.evaluate(a, tau, 1.0, &[v], &[k], None)
    }

    fn try_apply_phi_k_inner(
        &mut self,
        ext: &DynRefExtendedLinOp,
        v: MatRef<f64>,
        k: usize,
        _: Par,
    ) -> Result<Mat<f64>, StepError> {
        self.evaluate(
            ext.inner_lop(),
            ext.dt,
            1.0,
            &[v],
            &[k],
            ext.linearization(),
        )
    }

    fn apply_phi_k_v(
        &mut self,
        ext: &DynRefExtendedLinOp,
        tau: f64,
        vb: &[MatRef<'_, f64>],
        ks: &[usize],
        par: Par,
    ) -> Mat<f64> {
        self.try_apply_phi_k_v(ext, tau, vb, ks, par)
            .expect("PFD combination failed")
    }

    fn apply_phi_k(
        &mut self,
        a: &dyn LinOp<f64>,
        tau: f64,
        v: MatRef<f64>,
        k: usize,
        par: Par,
    ) -> Mat<f64> {
        self.try_apply_phi_k(a, tau, v, k, par)
            .expect("PFD product failed")
    }

    fn reset(&mut self) {
        self.solver.reset();
    }
}
