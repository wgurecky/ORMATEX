/*
 * Copyright(c) 2025,2026 UT-Battelle, LLC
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
//! Contour integral (Cauchy) matrix exponential and phi-function evaluation for
//! general `faer` linear operators ([`faer::matrix_free::LinOp`]).
//!
//! This module extends the partial fraction (pole) decomposition of
//! [`crate::matexp_cauchy`] from dense matrices to general sparse or
//! matrix-free linear operators $A$:
//!
//! $$ \sum_{j=0}^{m-1} \varphi_{k_j}(dt \thinspace A) \thinspace v_j
//!    \approx \left(\sum_{j:\, k_j = 0} \mathrm{Re}(\alpha_0)\thinspace v_j\right)
//!    + \mathrm{Re} \sum_{i=1}^{s} x_i, $$
//!
//! where each upper-half-plane pole $\theta_i$ solves a single complex shifted
//! linear system
//!
//! $$ (dt \thinspace A - \theta_i I)\thinspace x_i
//!    = \sum_{j=0}^{m-1} \frac{2 \alpha_i}{\theta_i^{k_j}} \thinspace v_j. $$
//!
//! Combining the right-hand sides before solving reduces a linear combination of
//! $m$ phi-function products to one complex linear solve per pole ($s$ solves
//! total, independent of $m$), without forming an augmented system.
//!
//! # Linear solvers and preconditioning
//!
//! Each complex shifted system is represented matrix-free by
//! [`ComplexShiftedLinOp`] ($W_i = \gamma_i I + s A$ with $s = dt$ and
//! $\gamma_i = -\theta_i$) and solved iteratively with right preconditioning so
//! that stopping tolerances apply directly to the true residual
//! $\Vert b_i - W_i x_i \Vert_2$. The linear solver is selectable via
//! [`CauchyLinearSolver`]:
//!
//! * [`CauchyLinearSolver::Gmres`] *(default)* — unrestarted complex GMRES via
//!   `faer_gmres::gmres`.
//! * [`CauchyLinearSolver::RestartedGmres`] — restarted complex GMRES via
//!   `faer_gmres::restarted_gmres` for bounded memory on large systems.
//! * [`CauchyLinearSolver::BiCgStab`] — complex BiCGSTAB via
//!   `faer::matrix_free::bicgstab::bicgstab`.
//!
//! For stiff operators, complex right preconditioners approximating
//! $(\gamma_i I + s A)^{-1}$ can be supplied either:
//!
//! * On the evaluator via [`ComplexPrecondBuilder`] (or
//!   [`OperatorCauchyExpm::with_precond_fn`]) and built/cached in
//!   [`OperatorCauchyExpm::try_prepare`] / [`LinOpPhikvEvaluator::apply_prepare`]; or
//! * On an [`crate::ode_sys::OdeSys`] via
//!   [`crate::ode_sys::OdeSys::fprecond_complex`] /
//!   [`crate::ode_sys::OdeSys::fprecond_complex_batch`] when stepping with
//!   exponential integrators ([`crate::ode_epirk::EpirkIntegrator`],
//!   [`crate::ode_exprb::ExprbIntegrator`]).
//!
//! # Parallelism
//!
//! By default (`pole_parallel = true`), the $s$ poles are solved in parallel on
//! the global rayon thread pool while each individual linear solve runs with
//! `solve_par = Par::Seq` to avoid thread oversubscription. For very large
//! systems where holding $s$ Krylov bases simultaneously is memory-prohibitive,
//! set `pole_parallel = false` and optionally set `solve_par` to a threaded
//! [`faer::Par`].
//!
//! # References
//!
//! * T. Schmelzer, L. N. Trefethen, "Evaluating matrix functions for
//!   exponential integrators via Caratheodory-Fejer approximation and contour
//!   integrals", Electronic Transactions on Numerical Analysis 29 (2007) 1-18.
//! * M. Pusa, "Rational approximations to the matrix exponential in burnup
//!   calculations", Nuclear Science and Engineering 169(2) (2011) 155-167,
//!   doi:10.13182/NSE10-81.

use crate::matexp_cauchy::{cram_poles_weights, parabolic_poles_weights};
use crate::matexp_traits::LinOpPhikvEvaluator;
use crate::ode_sys::{DynRefExtendedLinOp, StepError};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::{temp_mat_scratch, temp_mat_zeroed};
use faer::mat::AsMatMut;
use faer::matrix_free::bicgstab::{BicgParams, bicgstab, bicgstab_scratch};
use faer::matrix_free::{IdentityPrecond, InitialGuessStatus, LinOp, Precond};
use faer::prelude::*;
use faer::Par;
use faer_gmres::{gmres, restarted_gmres};
use faer_traits::math_utils::from_f64;
use faer_traits::{ComplexField, RealField};
use num_complex::Complex;
use num_traits::Float;
use rayon::prelude::*;
use reborrow::{Reborrow, ReborrowMut};
use statrs::function::factorial;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

/// Boxed, thread-safe complex right preconditioner for a single shifted pole system.
pub type ComplexPrecond<T> = Box<dyn Precond<Complex<T>> + Send>;

const LINEAR_FAILURE: usize = 2;
const INVALID_INPUT: usize = 5;
const NONFINITE_VALUE: usize = 6;

fn cauchy_error(error_code: usize, msg: impl Into<String>) -> StepError {
    StepError {
        error_code,
        msg: msg.into(),
    }
}

fn is_all_finite_real<T: Float>(m: MatRef<'_, T>) -> bool {
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            if !m[(i, j)].is_finite() {
                return false;
            }
        }
    }
    true
}

fn is_all_finite_complex<T: Float>(m: MatRef<'_, Complex<T>>) -> bool {
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            let z = m[(i, j)];
            if !z.re.is_finite() || !z.im.is_finite() {
                return false;
            }
        }
    }
    true
}

fn is_all_zero_complex<T: Float>(m: MatRef<'_, Complex<T>>) -> bool {
    let zero = T::zero();
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            let z = m[(i, j)];
            if z.re != zero || z.im != zero {
                return false;
            }
        }
    }
    true
}

/// Matrix-free complex shifted and scaled wrapper around a real [`LinOp`].
///
/// Given a real linear operator $A$, real scale $s$, and complex shift
/// $\gamma \in \mathbb{C}$, this operator applies
///
/// $$ W = \gamma I + s A $$
///
/// to complex matrices $Z = X + i Y$ via two real applications of $A$ (one for
/// $X = \mathrm{Re}(Z)$ and one for $Y = \mathrm{Im}(Z)$), using caller-supplied
/// [`MemStack`] scratch memory with no per-application heap allocation.
///
/// For a Cauchy pole $\theta_i$ and time step $dt$, the resolvent matrix
/// $dt \thinspace A - \theta_i I$ is constructed with `scale = dt` and
/// `gamma = -theta_i`, matching the $\gamma I + s J$ convention of
/// [`crate::ode_sys::ShiftedLinOp`] and [`crate::ode_sys::OdeSys::fprecond_complex`].
pub struct ComplexShiftedLinOp<'a, T: RealField> {
    inner: &'a dyn LinOp<T>,
    scale: T,
    gamma: Complex<T>,
}

impl<'a, T: RealField> ComplexShiftedLinOp<'a, T> {
    /// Creates a new complex shifted operator $W = \gamma I + s A$.
    ///
    /// # Arguments
    ///
    /// * `inner` - real square linear operator $A$
    /// * `scale` - real scale factor $s$ applied to $A$
    /// * `gamma` - complex diagonal shift $\gamma$
    pub fn new(inner: &'a dyn LinOp<T>, scale: T, gamma: Complex<T>) -> Self {
        Self {
            inner,
            scale,
            gamma,
        }
    }

    /// Returns the real scale factor $s$.
    pub fn scale(&self) -> T
    where
        T: Copy,
    {
        self.scale
    }

    /// Returns the complex diagonal shift $\gamma$.
    pub fn gamma(&self) -> Complex<T>
    where
        T: Copy,
    {
        self.gamma
    }
}

impl<'a, T: RealField + fmt::Debug> fmt::Debug for ComplexShiftedLinOp<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComplexShiftedLinOp")
            .field("nrows", &self.inner.nrows())
            .field("ncols", &self.inner.ncols())
            .field("scale", &self.scale)
            .field("gamma", &self.gamma)
            .finish()
    }
}

impl<'a, T> ComplexShiftedLinOp<'a, T>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    fn apply_with_gamma(
        &self,
        mut out: MatMut<'_, Complex<T>>,
        rhs: MatRef<'_, Complex<T>>,
        gamma: Complex<T>,
        par: Par,
        stack: &mut MemStack,
    ) {
        let n = self.inner.nrows();
        let ncols = rhs.ncols();
        assert_eq!(
            n,
            self.inner.ncols(),
            "ComplexShiftedLinOp requires a square inner operator"
        );
        assert_eq!(rhs.nrows(), n, "ComplexShiftedLinOp rhs row mismatch");
        assert_eq!(
            out.shape(),
            rhs.shape(),
            "ComplexShiftedLinOp output shape mismatch"
        );

        let zero = T::zero();
        if self.scale == zero {
            for j in 0..ncols {
                for i in 0..n {
                    out[(i, j)] = gamma * rhs[(i, j)];
                }
            }
            return;
        }

        let (mut in_buf, stack) = temp_mat_zeroed::<T, _, _>(n, ncols, stack);
        let mut in_buf = in_buf.as_mat_mut();
        let (mut out_buf, stack) = temp_mat_zeroed::<T, _, _>(n, ncols, stack);
        let mut out_buf = out_buf.as_mat_mut();

        // Real part: s * A * Re(Z) + Re(gamma) * Re(Z) - Im(gamma) * Im(Z)
        let mut any_nonzero_re = false;
        for j in 0..ncols {
            for i in 0..n {
                let re = rhs[(i, j)].re;
                in_buf[(i, j)] = re;
                if re != zero {
                    any_nonzero_re = true;
                }
            }
        }
        if any_nonzero_re {
            self.inner.apply(out_buf.rb_mut(), in_buf.rb(), par, stack);
        } else {
            out_buf.fill(zero);
        }
        for j in 0..ncols {
            for i in 0..n {
                let z = rhs[(i, j)];
                out[(i, j)].re =
                    self.scale * out_buf[(i, j)] + gamma.re * z.re - gamma.im * z.im;
            }
        }

        // Imaginary part: s * A * Im(Z) + Im(gamma) * Re(Z) + Re(gamma) * Im(Z)
        let mut any_nonzero_im = false;
        for j in 0..ncols {
            for i in 0..n {
                let im = rhs[(i, j)].im;
                in_buf[(i, j)] = im;
                if im != zero {
                    any_nonzero_im = true;
                }
            }
        }
        if any_nonzero_im {
            self.inner.apply(out_buf.rb_mut(), in_buf.rb(), par, stack);
        } else {
            out_buf.fill(zero);
        }
        for j in 0..ncols {
            for i in 0..n {
                let z = rhs[(i, j)];
                out[(i, j)].im =
                    self.scale * out_buf[(i, j)] + gamma.im * z.re + gamma.re * z.im;
            }
        }
    }
}

impl<'a, T> LinOp<Complex<T>> for ComplexShiftedLinOp<'a, T>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    fn apply_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        let n = self.inner.nrows();
        StackReq::all_of(&[
            temp_mat_scratch::<T>(n, rhs_ncols),
            temp_mat_scratch::<T>(n, rhs_ncols),
            self.inner.apply_scratch(rhs_ncols, par),
        ])
    }

    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    fn apply(
        &self,
        out: MatMut<'_, Complex<T>>,
        rhs: MatRef<'_, Complex<T>>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply_with_gamma(out, rhs, self.gamma, par, stack);
    }

    fn conj_apply(
        &self,
        out: MatMut<'_, Complex<T>>,
        rhs: MatRef<'_, Complex<T>>,
        par: Par,
        stack: &mut MemStack,
    ) {
        self.apply_with_gamma(out, rhs, self.gamma.conj(), par, stack);
    }
}

/// Iterative complex linear solver used for each pole system in [`OperatorCauchyExpm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CauchyLinearSolver {
    /// Full (unrestarted) complex GMRES via `faer_gmres::gmres` (default).
    ///
    /// Uses proper Hermitian inner products and unitary Givens rotations, and
    /// minimizes/checks the true residual under right preconditioning. Memory
    /// grows linearly with `max_iters`.
    Gmres,
    /// Restarted complex GMRES via `faer_gmres::restarted_gmres`.
    ///
    /// Bounds Krylov basis storage to `max_iter_inner + 1` complex vectors per
    /// active pole solve while allowing up to `max_iter_inner * max_iter_outer`
    /// total iterations.
    RestartedGmres {
        /// Maximum inner GMRES iterations per restart cycle (Krylov dimension).
        max_iter_inner: usize,
        /// Maximum number of outer restart cycles.
        max_iter_outer: usize,
    },
    /// Complex BiCGSTAB via `faer::matrix_free::bicgstab::bicgstab`.
    ///
    /// Uses $O(n)$ memory independent of iteration count.
    ///
    /// # Note
    ///
    /// In `faer 0.24.4`, `bicgstab` computes complex inner products using
    /// unconjugated `.transpose()` rather than Hermitian `.adjoint()`, which
    /// can cause breakdown or slow convergence on some complex systems. Prefer
    /// [`Self::Gmres`] or [`Self::RestartedGmres`] when robustness is required.
    BiCgStab,
}

impl Default for CauchyLinearSolver {
    fn default() -> Self {
        Self::Gmres
    }
}

/// Linear solver parameters and parallelism settings for [`OperatorCauchyExpm`].
#[derive(Clone, Copy, Debug)]
pub struct CauchySolverOptions {
    /// Iterative linear solver algorithm (default: [`CauchyLinearSolver::Gmres`]).
    pub solver: CauchyLinearSolver,
    /// Relative residual tolerance on the true residual $\Vert b - W x \Vert_2$
    /// (default: `1e-12`).
    pub rtol: f64,
    /// Absolute residual tolerance on the true residual $\Vert b - W x \Vert_2$
    /// (default: `0.0`).
    pub atol: f64,
    /// Maximum iterations per pole solve for `Gmres` and `BiCgStab` (default: `500`).
    /// Ignored by `RestartedGmres`, which uses `max_iter_inner` and `max_iter_outer`.
    pub max_iters: usize,
    /// `faer` parallelism used inside each individual pole's linear solve
    /// (default: `Par::Seq`).
    ///
    /// Because poles are solved in parallel by default (`pole_parallel = true`),
    /// `Par::Seq` is recommended to avoid thread oversubscription.
    pub solve_par: Par,
    /// Whether to solve the upper-half-plane poles in parallel with rayon
    /// (default: `true`).
    ///
    /// Set to `false` to solve poles sequentially, reducing peak Krylov basis
    /// memory by a factor of the number of poles $s$.
    pub pole_parallel: bool,
}

impl Default for CauchySolverOptions {
    fn default() -> Self {
        Self {
            solver: CauchyLinearSolver::Gmres,
            rtol: 1e-12,
            atol: 0.0,
            max_iters: 500,
            solve_par: Par::Seq,
            pole_parallel: true,
        }
    }
}

impl CauchySolverOptions {
    /// Set the iterative complex linear solver algorithm.
    pub fn with_solver(mut self, solver: CauchyLinearSolver) -> Self {
        self.solver = solver;
        self
    }

    /// Set the relative residual tolerance.
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Set the absolute residual tolerance.
    pub fn with_atol(mut self, atol: f64) -> Self {
        self.atol = atol;
        self
    }

    /// Set the maximum iterations per solve (used by `Gmres` and `BiCgStab`).
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set the `faer` parallelism inside each individual pole solve.
    pub fn with_solve_par(mut self, solve_par: Par) -> Self {
        self.solve_par = solve_par;
        self
    }

    /// Enable or disable rayon parallelism across the poles.
    pub fn with_pole_parallel(mut self, pole_parallel: bool) -> Self {
        self.pole_parallel = pole_parallel;
        self
    }

    /// Validate all solver options.
    ///
    /// # Errors
    ///
    /// Returns a static error description if tolerances are non-finite,
    /// negative, or both zero, or if any iteration limit is zero.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.rtol.is_finite()
            || self.rtol < 0.0
            || !self.atol.is_finite()
            || self.atol < 0.0
            || (self.rtol == 0.0 && self.atol == 0.0)
        {
            return Err(
                "rtol and atol must be finite and nonnegative, and at least one must be positive",
            );
        }
        match self.solver {
            CauchyLinearSolver::Gmres | CauchyLinearSolver::BiCgStab => {
                if self.max_iters == 0 {
                    return Err("max_iters must be positive");
                }
            }
            CauchyLinearSolver::RestartedGmres {
                max_iter_inner,
                max_iter_outer,
            } => {
                if max_iter_inner == 0 || max_iter_outer == 0 {
                    return Err("max_iter_inner and max_iter_outer must both be positive");
                }
            }
        }
        Ok(())
    }
}

/// Builds complex right preconditioners approximating $(\gamma_i I + s A)^{-1}$
/// for the poles of [`OperatorCauchyExpm`].
///
/// For each upper-half-plane pole $\theta_i$ and step scale $dt$, the complex
/// shifted system solved is $(dt \thinspace A - \theta_i I) x_i = b_i$, i.e.
/// $W_i = \gamma_i I + s A$ with $s = dt$ and $\gamma_i = -\theta_i$.
///
/// Returned preconditioners must be square, match the dimension of `a_lo`, and
/// approximate $W_i^{-1}$ for the duration of the linear solve. Returning
/// `Ok(None)` leaves that pole unpreconditioned; returning `Err(StepError)`
/// aborts setup and propagates the error.
pub trait ComplexPrecondBuilder<T: RealField>: Send + Sync {
    /// Build a complex right preconditioner for a single pole shift `gamma`
    /// ($\gamma_i = -\theta_i$) and real scale `scale` ($s = dt$).
    ///
    /// # Arguments
    ///
    /// * `a_lo` - real linear operator $A$
    /// * `state` - optional state vector (for example $y_0$ when called from
    ///   an exponential integrator's `apply_prepare`)
    /// * `scale` - real scale factor $s = dt$
    /// * `gamma` - complex shift $\gamma_i = -\theta_i$
    fn build_pole(
        &self,
        a_lo: &dyn LinOp<T>,
        state: Option<MatRef<'_, T>>,
        scale: T,
        gamma: Complex<T>,
    ) -> Result<Option<ComplexPrecond<T>>, StepError>;

    /// Build complex right preconditioners for all shifts in `gammas`.
    ///
    /// The default implementation calls [`Self::build_pole`] for each shift in
    /// parallel using rayon. Implementations that can share expensive setup
    /// work across poles (such as extracting the diagonal or assembling an
    /// approximate Jacobian once from `a_lo` or `state`) may override this
    /// method to perform the shared work once and then build each shifted
    /// preconditioner in parallel.
    fn build_all(
        &self,
        a_lo: &dyn LinOp<T>,
        state: Option<MatRef<'_, T>>,
        scale: T,
        gammas: &[Complex<T>],
    ) -> Result<Vec<Option<ComplexPrecond<T>>>, StepError>
    where
        T: Float + Send + Sync,
        Complex<T>: ComplexField<Real = T>,
    {
        gammas
            .par_iter()
            .map(|&gamma| self.build_pole(a_lo, state, scale, gamma))
            .collect()
    }
}

/// Closure adapter implementing [`ComplexPrecondBuilder`].
struct FnComplexPrecondBuilder<T, F> {
    factory: F,
    _marker: PhantomData<fn() -> T>,
}

/// Wraps a per-pole preconditioner closure as a shared [`ComplexPrecondBuilder`].
pub(crate) fn fn_precond_builder<T, F>(factory: F) -> Arc<dyn ComplexPrecondBuilder<T>>
where
    T: RealField + Float + Send + Sync + 'static,
    Complex<T>: ComplexField<Real = T>,
    F: Fn(
            &dyn LinOp<T>,
            Option<MatRef<'_, T>>,
            T,
            Complex<T>,
        ) -> Result<Option<ComplexPrecond<T>>, StepError>
        + Send
        + Sync
        + 'static,
{
    Arc::new(FnComplexPrecondBuilder {
        factory,
        _marker: PhantomData,
    })
}

impl<T, F> ComplexPrecondBuilder<T> for FnComplexPrecondBuilder<T, F>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
    F: Fn(
            &dyn LinOp<T>,
            Option<MatRef<'_, T>>,
            T,
            Complex<T>,
        ) -> Result<Option<ComplexPrecond<T>>, StepError>
        + Send
        + Sync,
{
    fn build_pole(
        &self,
        a_lo: &dyn LinOp<T>,
        state: Option<MatRef<'_, T>>,
        scale: T,
        gamma: Complex<T>,
    ) -> Result<Option<ComplexPrecond<T>>, StepError> {
        (self.factory)(a_lo, state, scale, gamma)
    }
}

/// Builds shifted complex Jacobi right preconditioners $\mathrm{diag}(\gamma + s d_k)^{-1}$
/// from a stored real diagonal vector $d = \mathrm{diag}(A)$.
///
/// Useful for constant operators or sparse matrices whose diagonal is known
/// ahead of time.
#[derive(Clone, Debug)]
pub struct DiagonalComplexPrecondBuilder<T: RealField> {
    diag: Col<T>,
}

impl<T> DiagonalComplexPrecondBuilder<T>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    /// Create a complex Jacobi builder from the diagonal entries of $A$.
    pub fn new(diag: Col<T>) -> Self {
        Self { diag }
    }

    /// Create a complex Jacobi builder by extracting the diagonal of a sparse matrix $A$.
    ///
    /// Missing diagonal entries are treated as zero.
    ///
    /// # Panics
    ///
    /// Panics if `a` is not square.
    pub fn from_sparse(a: SparseColMatRef<'_, usize, T>) -> Self {
        assert_eq!(
            a.nrows(),
            a.ncols(),
            "DiagonalComplexPrecondBuilder requires a square sparse matrix"
        );
        let n = a.nrows();
        let diag = Col::from_fn(n, |i| a.get(i, i).copied().unwrap_or_else(T::zero));
        Self { diag }
    }
}

fn build_complex_jacobi_from_diag<T>(
    diag: ColRef<'_, T>,
    scale: T,
    gamma: Complex<T>,
) -> Result<ComplexPrecond<T>, StepError>
where
    T: RealField + Float + Send + Sync + 'static,
    Complex<T>: ComplexField<Real = T>,
{
    let n = diag.nrows();
    let one = Complex::new(T::one(), T::zero());
    let zero = T::zero();
    let mut inv_diag = Col::<Complex<T>>::zeros(n);
    for i in 0..n {
        let shifted = Complex::new(gamma.re + scale * diag[i], gamma.im);
        if (shifted.re == zero && shifted.im == zero)
            || !shifted.re.is_finite()
            || !shifted.im.is_finite()
        {
            return Err(cauchy_error(
                LINEAR_FAILURE,
                format!("zero or non-finite shifted diagonal at row {i}"),
            ));
        }
        let inv = one / shifted;
        if !inv.re.is_finite() || !inv.im.is_finite() || (inv.re == zero && inv.im == zero) {
            return Err(cauchy_error(
                LINEAR_FAILURE,
                format!("non-finite or zero inverse diagonal at row {i}"),
            ));
        }
        inv_diag[i] = inv;
    }
    Ok(Box::new(inv_diag.into_diagonal()))
}

impl<T> ComplexPrecondBuilder<T> for DiagonalComplexPrecondBuilder<T>
where
    T: RealField + Float + Send + Sync + 'static,
    Complex<T>: ComplexField<Real = T>,
{
    fn build_pole(
        &self,
        a_lo: &dyn LinOp<T>,
        _state: Option<MatRef<'_, T>>,
        scale: T,
        gamma: Complex<T>,
    ) -> Result<Option<ComplexPrecond<T>>, StepError> {
        let n = a_lo.nrows();
        if self.diag.nrows() != n {
            return Err(cauchy_error(
                INVALID_INPUT,
                format!(
                    "DiagonalComplexPrecondBuilder has length {}; expected {n}",
                    self.diag.nrows()
                ),
            ));
        }
        Ok(Some(build_complex_jacobi_from_diag(
            self.diag.as_ref(),
            scale,
            gamma,
        )?))
    }
}

/// Matrix-free complex Jacobi preconditioner builder that probes $\mathrm{diag}(A)$
/// via unit vectors $e_j$.
///
/// Overrides [`ComplexPrecondBuilder::build_all`] so the diagonal of $A$ is
/// extracted **once** (in $n$ applications of `a_lo`) and then shifted for all
/// poles in parallel.
///
/// Because probing requires $n$ operator applications, this builder is intended
/// for small to medium operators or testing; for large PDE systems, prefer
/// [`crate::ode_sys::OdeSys::fprecond_complex`] or a problem-specific
/// [`ComplexPrecondBuilder`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbedDiagonalPrecondBuilder;

impl ProbedDiagonalPrecondBuilder {
    /// Creates a new matrix-free diagonal-probing complex Jacobi builder.
    pub fn new() -> Self {
        Self
    }

    fn probe_diagonal<T>(a_lo: &dyn LinOp<T>) -> Result<Col<T>, StepError>
    where
        T: RealField + Float + Send + Sync,
    {
        let n = a_lo.nrows();
        if n != a_lo.ncols() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "ProbedDiagonalPrecondBuilder requires a square operator",
            ));
        }
        let par = Par::Seq;
        let mut buf = MemBuffer::new(a_lo.apply_scratch(1, par));
        let mut e = Mat::<T>::zeros(n, 1);
        let mut col = Mat::<T>::zeros(n, 1);
        let mut diag = Col::<T>::zeros(n);
        for j in 0..n {
            if j > 0 {
                e[(j - 1, 0)] = T::zero();
            }
            e[(j, 0)] = T::one();
            a_lo.apply(col.as_mut(), e.as_ref(), par, MemStack::new(&mut buf));
            diag[j] = col[(j, 0)];
        }
        Ok(diag)
    }
}

impl<T> ComplexPrecondBuilder<T> for ProbedDiagonalPrecondBuilder
where
    T: RealField + Float + Send + Sync + 'static,
    Complex<T>: ComplexField<Real = T>,
{
    fn build_pole(
        &self,
        a_lo: &dyn LinOp<T>,
        _state: Option<MatRef<'_, T>>,
        scale: T,
        gamma: Complex<T>,
    ) -> Result<Option<ComplexPrecond<T>>, StepError> {
        let diag = Self::probe_diagonal(a_lo)?;
        Ok(Some(build_complex_jacobi_from_diag(
            diag.as_ref(),
            scale,
            gamma,
        )?))
    }

    fn build_all(
        &self,
        a_lo: &dyn LinOp<T>,
        _state: Option<MatRef<'_, T>>,
        scale: T,
        gammas: &[Complex<T>],
    ) -> Result<Vec<Option<ComplexPrecond<T>>>, StepError> {
        let diag = Self::probe_diagonal(a_lo)?;
        gammas
            .par_iter()
            .map(|&gamma| {
                build_complex_jacobi_from_diag(diag.as_ref(), scale, gamma).map(Some)
            })
            .collect()
    }
}

/// Sized adapter wrapping an optional `&dyn Precond<C>` for `faer::matrix_free::bicgstab`.
struct OptionalPrecondRef<'a, C: ComplexField> {
    dim: usize,
    inner: Option<&'a dyn Precond<C>>,
}

impl<'a, C: ComplexField> fmt::Debug for OptionalPrecondRef<'a, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OptionalPrecondRef")
            .field("dim", &self.dim)
            .field("has_inner", &self.inner.is_some())
            .finish()
    }
}

impl<'a, C: ComplexField> LinOp<C> for OptionalPrecondRef<'a, C> {
    fn apply_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.inner
            .map_or(StackReq::EMPTY, |p| p.apply_scratch(rhs_ncols, par))
    }

    fn nrows(&self) -> usize {
        self.dim
    }

    fn ncols(&self) -> usize {
        self.dim
    }

    fn apply(
        &self,
        mut out: MatMut<'_, C>,
        rhs: MatRef<'_, C>,
        par: Par,
        stack: &mut MemStack,
    ) {
        match self.inner {
            Some(p) => p.apply(out, rhs, par, stack),
            None => out.copy_from(rhs),
        }
    }

    fn conj_apply(
        &self,
        mut out: MatMut<'_, C>,
        rhs: MatRef<'_, C>,
        par: Par,
        stack: &mut MemStack,
    ) {
        match self.inner {
            Some(p) => p.conj_apply(out, rhs, par, stack),
            None => out.copy_from(rhs),
        }
    }
}

impl<'a, C: ComplexField> Precond<C> for OptionalPrecondRef<'a, C> {
    fn apply_in_place_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.inner
            .map_or(StackReq::EMPTY, |p| p.apply_in_place_scratch(rhs_ncols, par))
    }

    fn apply_in_place(&self, rhs: MatMut<'_, C>, par: Par, stack: &mut MemStack) {
        if let Some(p) = self.inner {
            p.apply_in_place(rhs, par, stack);
        }
    }

    fn conj_apply_in_place(&self, rhs: MatMut<'_, C>, par: Par, stack: &mut MemStack) {
        if let Some(p) = self.inner {
            p.conj_apply_in_place(rhs, par, stack);
        }
    }
}

/// Solve a single complex linear system $W x = b$ with optional right preconditioning.
///
/// Mirrors [`crate::newton::solve_linear_system`] in the complex case: validates
/// operator, RHS, solution, and preconditioner shapes, tracks the true residual
/// $\Vert b - W x \Vert_2$, and checks finiteness of the result.
pub(crate) fn solve_complex_linear_system<T>(
    operator: &impl LinOp<Complex<T>>,
    rhs: MatRef<'_, Complex<T>>,
    mut solution: MatMut<'_, Complex<T>>,
    preconditioner: Option<&dyn Precond<Complex<T>>>,
    options: &CauchySolverOptions,
) -> Result<(T, usize), StepError>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    let n = rhs.nrows();
    if rhs.ncols() != 1
        || solution.shape() != rhs.shape()
        || operator.nrows() != n
        || operator.ncols() != n
    {
        return Err(cauchy_error(
            INVALID_INPUT,
            "complex linear system requires a square operator and a matching column vector",
        ));
    }
    if let Some(p) = preconditioner {
        if p.nrows() != n || p.ncols() != n {
            return Err(cauchy_error(
                INVALID_INPUT,
                format!(
                    "preconditioner has shape {}x{}; expected {n}x{n}",
                    p.nrows(),
                    p.ncols()
                ),
            ));
        }
    }
    if !is_all_finite_complex(rhs) {
        return Err(cauchy_error(
            NONFINITE_VALUE,
            "non-finite right-hand side in complex linear solve",
        ));
    }
    if n == 0 || is_all_zero_complex(rhs) {
        solution.fill(Complex::new(T::zero(), T::zero()));
        return Ok((T::zero(), 0));
    }

    let rtol = from_f64::<T>(options.rtol);
    let atol = from_f64::<T>(options.atol);
    let par = options.solve_par;

    let (residual_norm, iterations) = match options.solver {
        CauchyLinearSolver::Gmres => gmres(
            operator,
            rhs,
            solution.rb_mut(),
            options.max_iters,
            rtol,
            atol,
            None,
            preconditioner,
            par,
        )
        .map_err(|err| cauchy_error(LINEAR_FAILURE, err.to_string()))?,
        CauchyLinearSolver::RestartedGmres {
            max_iter_inner,
            max_iter_outer,
        } => restarted_gmres(
            operator,
            rhs,
            solution.rb_mut(),
            max_iter_inner,
            max_iter_outer,
            rtol,
            atol,
            None,
            preconditioner,
            par,
        )
        .map_err(|err| cauchy_error(LINEAR_FAILURE, err.to_string()))?,
        CauchyLinearSolver::BiCgStab => {
            let left_precond = IdentityPrecond { dim: n };
            let right_precond = OptionalPrecondRef {
                dim: n,
                inner: preconditioner,
            };
            let mut params = BicgParams::<T>::default();
            // Always use MaybeNonZero with explicitly zeroed `solution` to avoid
            // faer 0.24.4's uninitialized residual bug under InitialGuessStatus::Zero.
            // ComplexShiftedLinOp short-circuits zero inputs so this costs zero inner matvecs.
            params.initial_guess = InitialGuessStatus::MaybeNonZero;
            params.rel_tolerance = rtol;
            params.abs_tolerance = atol;
            params.max_iters = options.max_iters;

            let req = bicgstab_scratch(&left_precond, &right_precond, operator, 1, par);
            let mut buf = MemBuffer::new(req);
            let info = bicgstab(
                solution.rb_mut(),
                &left_precond,
                &right_precond,
                operator,
                rhs,
                params,
                |_| {},
                par,
                MemStack::new(&mut buf),
            )
            .map_err(|err| {
                cauchy_error(
                    LINEAR_FAILURE,
                    format!("BiCGSTAB did not converge: {err:?}"),
                )
            })?;
            (info.abs_residual, info.iter_count)
        }
    };

    if !residual_norm.is_finite() || !is_all_finite_complex(solution.rb()) {
        return Err(cauchy_error(
            NONFINITE_VALUE,
            "non-finite complex linear solve result",
        ));
    }

    Ok((residual_norm, iterations))
}

/// Resolved per-pole complex right preconditioners for a single evaluation call.
enum ResolvedPreconds<'a, 'p, T: RealField> {
    External(&'a [Option<Box<dyn Precond<Complex<T>> + Send + 'p>>]),
    Cached(&'a [Option<ComplexPrecond<T>>]),
    Temp(Vec<Option<ComplexPrecond<T>>>),
    None(usize),
}

impl<'a, 'p, T: RealField> ResolvedPreconds<'a, 'p, T>
where
    Complex<T>: ComplexField<Real = T>,
{
    fn as_refs(&self) -> Vec<Option<&dyn Precond<Complex<T>>>> {
        match self {
            Self::External(slice) => slice
                .iter()
                .map(|p| p.as_deref().map(|b| b as &dyn Precond<Complex<T>>))
                .collect(),
            Self::Cached(slice) => slice
                .iter()
                .map(|p| p.as_deref().map(|b| b as &dyn Precond<Complex<T>>))
                .collect(),
            Self::Temp(vec) => vec
                .iter()
                .map(|p| p.as_deref().map(|b| b as &dyn Precond<Complex<T>>))
                .collect(),
            Self::None(s) => vec![None; *s],
        }
    }
}

/// Partial fraction (contour integral) evaluator of $\exp(dt \thinspace A) v$
/// and $\sum_j \varphi_{k_j}(dt \thinspace A) v_j$ for general `faer` linear
/// operators ([`LinOp`]).
///
/// Stores the $s$ upper-half-plane poles $\theta_i$, weights $\alpha_i$, and
/// offset $\alpha_0$ of a rational approximation (see [`gen_cram_operator_expm`]
/// and [`gen_parabolic_operator_expm`]), together with iterative solver options
/// ([`CauchySolverOptions`]) and optional complex right preconditioners built
/// via [`ComplexPrecondBuilder`] and cached by [`Self::try_prepare`] /
/// [`LinOpPhikvEvaluator::apply_prepare`].
///
/// Implements [`LinOpPhikvEvaluator`] for `T = f64`, so it can be used directly
/// in [`crate::ode_epirk::EpirkIntegrator`] and
/// [`crate::ode_exprb::ExprbIntegrator`].
pub struct OperatorCauchyExpm<T: RealField = f64> {
    /// Upper-half-plane poles $\theta_i$ ($s \times 1$).
    theta: Mat<Complex<T>>,
    /// Complex weights $\alpha_i$ ($s \times 1$).
    alpha: Mat<Complex<T>>,
    /// Limit at infinity $\alpha_0$.
    alpha_0: Complex<T>,
    /// Iterative complex solver and parallelism options.
    options: CauchySolverOptions,
    /// Optional builder used by `try_prepare` / `apply_prepare` (and on-the-fly
    /// if no preconditioners are cached) to construct per-pole complex right
    /// preconditioners.
    precond_builder: Option<Arc<dyn ComplexPrecondBuilder<T>>>,
    /// Cached per-pole complex right preconditioners built by `try_prepare` /
    /// `apply_prepare`.
    preconditioners: Option<Vec<Option<ComplexPrecond<T>>>>,
    /// Extra stdout diagnostics per pole solve.
    verbose: bool,
}

impl<T: RealField> fmt::Debug for OperatorCauchyExpm<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OperatorCauchyExpm")
            .field("order", &(self.theta.nrows() * 2))
            .field("num_poles", &self.theta.nrows())
            .field("options", &self.options)
            .field("has_precond_builder", &self.precond_builder.is_some())
            .field(
                "has_cached_preconditioners",
                &self.preconditioners.is_some(),
            )
            .field("verbose", &self.verbose)
            .finish()
    }
}

impl<T> OperatorCauchyExpm<T>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    /// Creates an operator contour integral evaluator from poles, weights, and
    /// solver options.
    ///
    /// # Arguments
    ///
    /// * `theta` - column matrix of the $s \ge 1$ upper-half-plane poles $\theta_i$
    /// * `alpha` - column matrix of the $s$ weights $\alpha_i$
    /// * `alpha_0` - offset $\alpha_0$ (the limit of the approximation at infinity)
    /// * `options` - iterative solver tolerances, iteration limits, and parallelism
    ///
    /// # Panics
    ///
    /// Panics if `theta` and `alpha` have different row counts, if `theta` is
    /// empty, or if `options.validate()` fails.
    pub fn new(
        theta: MatRef<'_, Complex<T>>,
        alpha: MatRef<'_, Complex<T>>,
        alpha_0: Complex<T>,
        options: CauchySolverOptions,
    ) -> Self {
        assert!(
            theta.nrows() > 0,
            "OperatorCauchyExpm requires at least one pole"
        );
        assert_eq!(
            theta.nrows(),
            alpha.nrows(),
            "n theta must equal n alpha"
        );
        options.validate().expect("invalid CauchySolverOptions");
        Self {
            theta: theta.to_owned(),
            alpha: alpha.to_owned(),
            alpha_0,
            options,
            precond_builder: None,
            preconditioners: None,
            verbose: false,
        }
    }

    /// Total order $2s$ of the rational approximation.
    pub fn order(&self) -> usize {
        self.theta.nrows() * 2
    }

    /// Number of stored upper-half-plane poles $s$.
    pub fn num_poles(&self) -> usize {
        self.theta.nrows()
    }

    /// Borrow the stored upper-half-plane poles $\theta_i$ ($s \times 1$).
    pub fn poles(&self) -> MatRef<'_, Complex<T>> {
        self.theta.as_ref()
    }

    /// Return the complex shifts $\gamma_i = -\theta_i$ corresponding to
    /// $W_i = \gamma_i I + dt \thinspace A = dt \thinspace A - \theta_i I$.
    pub fn shifts(&self) -> Vec<Complex<T>> {
        (0..self.theta.nrows())
            .map(|i| -self.theta[(i, 0)])
            .collect()
    }

    /// Return the current linear solver options.
    pub fn options(&self) -> CauchySolverOptions {
        self.options
    }

    /// Replace the linear solver options (builder style).
    ///
    /// # Panics
    ///
    /// Panics if `options.validate()` fails.
    pub fn with_options(mut self, options: CauchySolverOptions) -> Self {
        self.set_options(options);
        self
    }

    /// Replace the linear solver options.
    ///
    /// # Panics
    ///
    /// Panics if `options.validate()` fails.
    pub fn set_options(&mut self, options: CauchySolverOptions) {
        options.validate().expect("invalid CauchySolverOptions");
        self.options = options;
    }

    /// Select the iterative linear solver algorithm (builder style).
    ///
    /// # Panics
    ///
    /// Panics if the resulting options fail validation.
    pub fn with_solver(mut self, solver: CauchyLinearSolver) -> Self {
        self.set_solver(solver);
        self
    }

    /// Select the iterative linear solver algorithm.
    ///
    /// # Panics
    ///
    /// Panics if the resulting options fail validation.
    pub fn set_solver(&mut self, solver: CauchyLinearSolver) {
        let mut next = self.options;
        next.solver = solver;
        next.validate().expect("invalid CauchySolverOptions");
        self.options = next;
    }

    /// Enable or disable verbose stdout diagnostics per pole solve.
    pub fn set_verbosity(&mut self, verbose: bool) {
        self.verbose = verbose;
    }

    /// Attach a [`ComplexPrecondBuilder`] used by [`Self::try_prepare`] /
    /// [`LinOpPhikvEvaluator::apply_prepare`] (builder style).
    pub fn with_precond_builder<B>(mut self, builder: B) -> Self
    where
        B: ComplexPrecondBuilder<T> + 'static,
    {
        self.set_precond_builder(Some(Arc::new(builder)));
        self
    }

    /// Attach a shared `Arc<dyn ComplexPrecondBuilder<T>>` (builder style).
    pub fn with_shared_precond_builder(
        mut self,
        builder: Arc<dyn ComplexPrecondBuilder<T>>,
    ) -> Self {
        self.set_precond_builder(Some(builder));
        self
    }

    /// Set or clear the complex preconditioner builder.
    ///
    /// Also clears any previously cached preconditioners.
    pub fn set_precond_builder(&mut self, builder: Option<Arc<dyn ComplexPrecondBuilder<T>>>) {
        self.precond_builder = builder;
        self.preconditioners = None;
    }

    /// Attach a per-pole complex preconditioner factory closure (builder style).
    ///
    /// Mirrors `gf_precond` in [`crate::newton::jac_newton`]: for each pole
    /// shift $\gamma_i = -\theta_i$ and real scale $s = dt$, the closure
    /// constructs an optional right preconditioner approximating
    /// $(\gamma_i I + s A)^{-1}$.
    pub fn with_precond_fn<F>(mut self, factory: F) -> Self
    where
        T: 'static,
        F: Fn(
                &dyn LinOp<T>,
                Option<MatRef<'_, T>>,
                T,
                Complex<T>,
            ) -> Result<Option<ComplexPrecond<T>>, StepError>
            + Send
            + Sync
            + 'static,
    {
        self.set_precond_fn(factory);
        self
    }

    /// Set a per-pole complex preconditioner factory closure.
    ///
    /// Also clears any previously cached preconditioners.
    pub fn set_precond_fn<F>(&mut self, factory: F)
    where
        T: 'static,
        F: Fn(
                &dyn LinOp<T>,
                Option<MatRef<'_, T>>,
                T,
                Complex<T>,
            ) -> Result<Option<ComplexPrecond<T>>, StepError>
            + Send
            + Sync
            + 'static,
    {
        self.set_precond_builder(Some(fn_precond_builder(factory)));
    }

    /// Install pre-built complex right preconditioners directly into the cache.
    ///
    /// # Panics
    ///
    /// Panics if `preconditioners.len() != self.num_poles()`.
    pub fn set_preconditioners(&mut self, preconditioners: Vec<Option<ComplexPrecond<T>>>) {
        assert_eq!(
            preconditioners.len(),
            self.num_poles(),
            "number of preconditioners must match number of upper-half-plane poles"
        );
        self.preconditioners = Some(preconditioners);
    }

    /// Drop any cached preconditioners built by [`Self::try_prepare`] or
    /// [`Self::set_preconditioners`].
    pub fn clear_preconditioners(&mut self) {
        self.preconditioners = None;
    }

    /// Returns `true` if cached complex preconditioners are currently stored.
    pub fn has_cached_preconditioners(&self) -> bool {
        self.preconditioners.is_some()
    }

    fn validate_precond_shapes<'p>(
        &self,
        preconds: &[Option<Box<dyn Precond<Complex<T>> + Send + 'p>>],
        n: usize,
    ) -> Result<(), StepError> {
        let s = self.num_poles();
        if preconds.len() != s {
            return Err(cauchy_error(
                INVALID_INPUT,
                format!(
                    "expected {s} complex preconditioners (one per pole); got {}",
                    preconds.len()
                ),
            ));
        }
        for (i, precond) in preconds.iter().enumerate() {
            if let Some(p) = precond {
                if p.nrows() != n || p.ncols() != n {
                    return Err(cauchy_error(
                        INVALID_INPUT,
                        format!(
                            "pole {i} preconditioner has shape {}x{}; expected {n}x{n}",
                            p.nrows(),
                            p.ncols()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn resolve_preconds<'a, 'p>(
        &'a self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        n: usize,
        external_preconds: Option<&'a [Option<Box<dyn Precond<Complex<T>> + Send + 'p>>]>,
    ) -> Result<ResolvedPreconds<'a, 'p, T>, StepError> {
        let s = self.num_poles();
        if let Some(ext) = external_preconds {
            self.validate_precond_shapes(ext, n)?;
            Ok(ResolvedPreconds::External(ext))
        } else if let Some(cached) = &self.preconditioners {
            self.validate_precond_shapes(cached, n)?;
            Ok(ResolvedPreconds::Cached(cached))
        } else if dt != 0.0 {
            if let Some(builder) = &self.precond_builder {
                let gammas = self.shifts();
                let built = builder.build_all(a_lo, None, from_f64::<T>(dt), &gammas)?;
                self.validate_precond_shapes(&built, n)?;
                Ok(ResolvedPreconds::Temp(built))
            } else {
                Ok(ResolvedPreconds::None(s))
            }
        } else {
            Ok(ResolvedPreconds::None(s))
        }
    }

    /// Build and cache complex right preconditioners for $(dt \thinspace A - \theta_i I)$
    /// using the configured [`ComplexPrecondBuilder`], if any.
    ///
    /// If no preconditioner builder is configured, clears any cached
    /// preconditioners and returns `Ok(())`.
    ///
    /// # Arguments
    ///
    /// * `a_lo` - real square linear operator $A$
    /// * `dt` - real time step scale factor
    /// * `state` - optional state vector passed through to the builder
    ///
    /// # Errors
    ///
    /// Returns a [`StepError`] if `a_lo` is not square, `dt` is not finite,
    /// preconditioner setup fails, or any returned preconditioner has the wrong
    /// shape.
    pub fn try_prepare(
        &mut self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        state: Option<MatRef<'_, T>>,
    ) -> Result<(), StepError> {
        let n = a_lo.nrows();
        if n != a_lo.ncols() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "OperatorCauchyExpm::try_prepare requires a square operator",
            ));
        }
        if !dt.is_finite() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "time step dt must be finite",
            ));
        }

        let Some(builder) = &self.precond_builder else {
            self.preconditioners = None;
            return Ok(());
        };

        let gammas = self.shifts();
        let scale = from_f64::<T>(dt);
        let built = builder.build_all(a_lo, state, scale, &gammas)?;
        self.validate_precond_shapes(&built, n)?;
        self.preconditioners = Some(built);
        Ok(())
    }

    /// Core solver for a single summed column $\sum_{j=0}^{m-1} \varphi_{k_j}(dt \thinspace A) v_j$
    /// using already-resolved per-pole preconditioner references.
    fn solve_summed_column(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        vb: MatRef<'_, T>,
        ks: &[usize],
        pole_preconds: &[Option<&dyn Precond<Complex<T>>>],
    ) -> Result<Mat<T>, StepError> {
        let n = a_lo.nrows();
        let s = self.num_poles();

        if dt == 0.0 {
            let mut exact = Mat::<T>::zeros(n, 1);
            for (j, &k) in ks.iter().enumerate() {
                let inv_fact = from_f64::<T>(1.0 / factorial::factorial(k as u64));
                let mut col0 = exact.col_mut(0);
                col0 += Scale(inv_fact) * vb.col(j);
            }
            if !is_all_finite_real(exact.as_ref()) {
                return Err(cauchy_error(
                    NONFINITE_VALUE,
                    "non-finite result at dt = 0",
                ));
            }
            return Ok(exact);
        }

        let scale = from_f64::<T>(dt);
        let two = from_f64::<Complex<T>>(2.0);
        let zero_c = Complex::new(T::zero(), T::zero());

        let solve_pole = |i: usize| -> Result<Mat<Complex<T>>, StepError> {
            let theta_i = self.theta[(i, 0)];
            let alpha_i = self.alpha[(i, 0)];

            let mut coeffs = Vec::with_capacity(ks.len());
            for &k in ks {
                let denom = theta_i.powi(k as i32);
                let c = (two * alpha_i) / denom;
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(cauchy_error(
                        NONFINITE_VALUE,
                        format!("non-finite PFD weight for pole {i} and phi order {k}"),
                    ));
                }
                coeffs.push(c);
            }

            // Combine all RHS columns into a single complex RHS vector for pole i:
            // b_i = sum_j (2 * alpha_i / theta_i^{k_j}) * v_j
            let mut rhs_i = Mat::<Complex<T>>::zeros(n, 1);
            for (j, &c) in coeffs.iter().enumerate() {
                if c == zero_c {
                    continue;
                }
                for r in 0..n {
                    let v_rj = vb[(r, j)];
                    rhs_i[(r, 0)].re = rhs_i[(r, 0)].re + c.re * v_rj;
                    rhs_i[(r, 0)].im = rhs_i[(r, 0)].im + c.im * v_rj;
                }
            }

            let op = ComplexShiftedLinOp::new(a_lo, scale, -theta_i);
            let mut sol_i = Mat::<Complex<T>>::zeros(n, 1);
            let (res_norm, iters) = solve_complex_linear_system(
                &op,
                rhs_i.as_ref(),
                sol_i.as_mut(),
                pole_preconds[i],
                &self.options,
            )
            .map_err(|mut err| {
                err.msg = format!("Cauchy pole {i}: {err}");
                err
            })?;

            if self.verbose {
                println!(
                    "Cauchy pole {i}: solver={:?}, iters={iters}, residual={:.6e}",
                    self.options.solver,
                    res_norm.to_f64().unwrap_or(f64::NAN)
                );
            }
            log::info!(
                "Cauchy pole {i}: solver={:?}, iters={iters}, residual={:.6e}",
                self.options.solver,
                res_norm.to_f64().unwrap_or(f64::NAN)
            );
            Ok(sol_i)
        };

        let solved_poles: Vec<Mat<Complex<T>>> = if self.options.pole_parallel {
            (0..s)
                .into_par_iter()
                .map(solve_pole)
                .collect::<Result<Vec<_>, StepError>>()?
        } else {
            (0..s)
                .map(solve_pole)
                .collect::<Result<Vec<_>, StepError>>()?
        };

        // Sum real parts across poles into a single column vector
        let mut r_v = Mat::<T>::zeros(n, 1);
        for sol_i in &solved_poles {
            for r in 0..n {
                r_v[(r, 0)] = r_v[(r, 0)] + sol_i[(r, 0)].re;
            }
        }

        // Apply alpha_0 shift to the summed output column for every phi_0 term
        for (idx, &k) in ks.iter().enumerate() {
            if k == 0 {
                let mut r_col = r_v.col_mut(0);
                r_col += Scale(self.alpha_0.re) * vb.col(idx);
            }
        }

        if !is_all_finite_real(r_v.as_ref()) {
            return Err(cauchy_error(
                NONFINITE_VALUE,
                "non-finite Cauchy phi-function output",
            ));
        }

        Ok(r_v)
    }

    /// Evaluates $\sum_{j=0}^{m-1} \varphi_{k_j}(dt \thinspace A) \thinspace v_j$
    /// where column `j` of `vb` is $v_j$ and `ks[j]` is $k_j$, using optional
    /// caller-supplied borrowed complex right preconditioners.
    ///
    /// Preconditioner precedence:
    /// 1. `external_preconds` if `Some`;
    /// 2. cached preconditioners from [`Self::try_prepare`] /
    ///    [`Self::set_preconditioners`] if present;
    /// 3. temporary preconditioners built from the configured
    ///    [`ComplexPrecondBuilder`] if present;
    /// 4. unpreconditioned solves.
    ///
    /// # Errors
    ///
    /// Returns a [`StepError`] on invalid shapes/options, preconditioner setup
    /// error, linear solver non-convergence/breakdown, or non-finite values.
    pub fn try_phik_apply_with_preconds<'p>(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        vb: MatRef<'_, T>,
        ks: &[usize],
        external_preconds: Option<&[Option<Box<dyn Precond<Complex<T>> + Send + 'p>>]>,
    ) -> Result<Mat<T>, StepError> {
        self.options
            .validate()
            .map_err(|msg| cauchy_error(INVALID_INPUT, msg))?;
        let n = a_lo.nrows();
        if n != a_lo.ncols() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "OperatorCauchyExpm requires a square linear operator",
            ));
        }
        if !dt.is_finite() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "time step dt must be finite",
            ));
        }
        if ks.is_empty() || vb.ncols() != ks.len() || vb.nrows() != n {
            return Err(cauchy_error(
                INVALID_INPUT,
                "vb dimensions must match operator size and ks length (non-empty)",
            ));
        }
        if !is_all_finite_real(vb) {
            return Err(cauchy_error(
                NONFINITE_VALUE,
                "non-finite input vector in Cauchy phi-function evaluation",
            ));
        }
        if n == 0 {
            return Ok(Mat::zeros(0, 1));
        }

        let resolved = self.resolve_preconds(a_lo, dt, n, external_preconds)?;
        let pole_preconds = resolved.as_refs();
        self.solve_summed_column(a_lo, dt, vb, ks, &pole_preconds)
    }

    /// Evaluates $\sum_{j=0}^{m-1} \varphi_{k_j}(dt \thinspace A) \thinspace v_j$
    /// where column `j` of `vb` is $v_j$ and `ks[j]` is $k_j$.
    ///
    /// Mirrors [`crate::matexp_cauchy::CauchyExpm::phik_dense_apply_cauchy`] for
    /// general [`LinOp`]s.
    ///
    /// # Errors
    ///
    /// Returns a [`StepError`] on invalid inputs, preconditioner setup failure,
    /// linear solver failure, or non-finite values.
    pub fn try_phik_apply(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        vb: MatRef<'_, T>,
        ks: &[usize],
    ) -> Result<Mat<T>, StepError> {
        self.try_phik_apply_with_preconds(a_lo, dt, vb, ks, None)
    }

    /// Evaluates $\sum_{j} \varphi_{k_j}(dt \thinspace A) \thinspace v_j$ from a
    /// slice of matrices `vb`, using optional caller-supplied complex right
    /// preconditioners.
    ///
    /// All entries of `vb` must share the same shape `(a_lo.nrows(), ncols)`.
    /// When `ncols > 1`, each column is evaluated independently while reusing
    /// the same resolved preconditioners.
    pub fn try_apply_phi_k_v_with_preconds<'p>(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        vb: &[MatRef<'_, T>],
        ks: &[usize],
        external_preconds: Option<&[Option<Box<dyn Precond<Complex<T>> + Send + 'p>>]>,
    ) -> Result<Mat<T>, StepError> {
        self.options
            .validate()
            .map_err(|msg| cauchy_error(INVALID_INPUT, msg))?;
        let n = a_lo.nrows();
        if n != a_lo.ncols() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "OperatorCauchyExpm requires a square linear operator",
            ));
        }
        if !dt.is_finite() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "time step dt must be finite",
            ));
        }
        if vb.is_empty() || vb.len() != ks.len() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "vb must be non-empty and match ks length",
            ));
        }
        let ncols = vb[0].ncols();
        for v in vb {
            if v.nrows() != n || v.ncols() != ncols {
                return Err(cauchy_error(
                    INVALID_INPUT,
                    "all vectors in vb must have matching shape and match operator rows",
                ));
            }
            if !is_all_finite_real(*v) {
                return Err(cauchy_error(
                    NONFINITE_VALUE,
                    "non-finite input vector in Cauchy phi-function evaluation",
                ));
            }
        }
        if n == 0 || ncols == 0 {
            return Ok(Mat::zeros(n, ncols));
        }

        // Resolve preconditioners once across all output columns.
        let resolved = self.resolve_preconds(a_lo, dt, n, external_preconds)?;
        let pole_preconds = resolved.as_refs();

        let mut out = Mat::<T>::zeros(n, ncols);
        let mut vb_col = Mat::<T>::zeros(n, vb.len());
        for c in 0..ncols {
            for (j, v) in vb.iter().enumerate() {
                vb_col.col_mut(j).copy_from(v.col(c));
            }
            let solved_col =
                self.solve_summed_column(a_lo, dt, vb_col.as_ref(), ks, &pole_preconds)?;
            out.col_mut(c).copy_from(solved_col.col(0));
        }
        Ok(out)
    }

    /// Evaluates $\sum_{j} \varphi_{k_j}(dt \thinspace A) \thinspace v_j$ from a
    /// slice of column vectors (or equal-shape matrices) `vb`.
    pub fn try_apply_phi_k_v(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        vb: &[MatRef<'_, T>],
        ks: &[usize],
    ) -> Result<Mat<T>, StepError> {
        self.try_apply_phi_k_v_with_preconds(a_lo, dt, vb, ks, None)
    }

    /// Evaluates $\varphi_k(dt \thinspace A) v_0$ using optional caller-supplied
    /// complex right preconditioners.
    ///
    /// Supports both single-column vectors and multi-column matrices `v0`.
    pub fn try_apply_phi_k_with_preconds<'p>(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        v0: MatRef<'_, T>,
        k: usize,
        external_preconds: Option<&[Option<Box<dyn Precond<Complex<T>> + Send + 'p>>]>,
    ) -> Result<Mat<T>, StepError> {
        self.try_apply_phi_k_v_with_preconds(a_lo, dt, &[v0], &[k], external_preconds)
    }

    /// Evaluates $\varphi_k(dt \thinspace A) v_0$ for a general [`LinOp`].
    ///
    /// Supports both single-column vectors and multi-column matrices `v0` (for
    /// example passing `Mat::identity(n, n)` recovers the dense matrix
    /// $\varphi_k(dt \thinspace A)$).
    pub fn try_apply_phi_k(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        v0: MatRef<'_, T>,
        k: usize,
    ) -> Result<Mat<T>, StepError> {
        self.try_apply_phi_k_with_preconds(a_lo, dt, v0, k, None)
    }

    /// Evaluates $\exp(dt \thinspace A) v_0$ for a general [`LinOp`].
    ///
    /// Alias to [`Self::try_apply_phi_k`] with $k = 0$.
    pub fn try_matexp_apply(
        &self,
        a_lo: &dyn LinOp<T>,
        dt: f64,
        v0: MatRef<'_, T>,
    ) -> Result<Mat<T>, StepError> {
        self.try_apply_phi_k(a_lo, dt, v0, 0)
    }
}

impl OperatorCauchyExpm<f64> {
    fn try_apply_ext_with_preconds<'p>(
        &self,
        ext_a_lo: &DynRefExtendedLinOp,
        tau: f64,
        vb: &[MatRef<'_, f64>],
        external_preconds: Option<&[Option<Box<dyn Precond<c64> + Send + 'p>>]>,
    ) -> Result<Mat<f64>, StepError> {
        if !tau.is_finite() {
            return Err(cauchy_error(
                INVALID_INPUT,
                "time scale tau must be finite",
            ));
        }
        let inner_a = ext_a_lo.inner_lop();
        let eff_dt = tau * ext_a_lo.scale();
        let ks: Vec<usize> = (0..vb.len()).collect();

        if tau == 1.0 {
            return self.try_apply_phi_k_v_with_preconds(
                inner_a,
                eff_dt,
                vb,
                &ks,
                external_preconds,
            );
        }

        // The first n rows of exp(tau * [[t*A, B], [0, K]]) * [v0; 0; ...; 1]
        // equal sum_{j=0}^{p} tau^j * phi_j(tau * t * A) * v_j.
        let mut scaled_owned: Vec<Mat<f64>> = Vec::with_capacity(vb.len());
        let mut tau_pow = 1.0_f64;
        for v in vb {
            scaled_owned.push(Scale(tau_pow) * *v);
            tau_pow *= tau;
        }
        let scaled_refs: Vec<MatRef<'_, f64>> = scaled_owned.iter().map(|m| m.as_ref()).collect();
        self.try_apply_phi_k_v_with_preconds(
            inner_a,
            eff_dt,
            &scaled_refs,
            &ks,
            external_preconds,
        )
    }
}

impl LinOpPhikvEvaluator for OperatorCauchyExpm<f64> {
    fn apply_phi_k_v(
        &mut self,
        a_lo: &DynRefExtendedLinOp,
        dt: f64,
        vb: &Vec<MatRef<f64>>,
    ) -> Mat<f64> {
        self.try_apply_ext_with_preconds(a_lo, dt, vb, None)
            .expect("OperatorCauchyExpm::apply_phi_k_v failed")
    }

    fn apply_phi_k(
        &mut self,
        a_lo: &dyn LinOp<f64>,
        dt: f64,
        v: MatRef<f64>,
        k: usize,
    ) -> Mat<f64> {
        self.try_apply_phi_k(a_lo, dt, v, k)
            .expect("OperatorCauchyExpm::apply_phi_k failed")
    }

    fn apply_prepare(
        &mut self,
        a_lo: &dyn LinOp<f64>,
        dt: f64,
        v: MatRef<f64>,
        _k: usize,
        _ext: Option<(&DynRefExtendedLinOp, &Vec<MatRef<f64>>)>,
    ) {
        self.try_prepare(a_lo, dt, Some(v))
            .expect("OperatorCauchyExpm::apply_prepare failed");
    }

    fn try_apply_prepare(
        &mut self,
        a_lo: &dyn LinOp<f64>,
        dt: f64,
        v: MatRef<f64>,
        _k: usize,
        _ext: Option<(&DynRefExtendedLinOp, &Vec<MatRef<f64>>)>,
    ) -> Result<(), StepError> {
        self.try_prepare(a_lo, dt, Some(v))
    }

    fn complex_precond_shifts(&self) -> Option<Vec<c64>> {
        Some(self.shifts())
    }

    fn try_apply_phi_k_v_precond<'p>(
        &mut self,
        a_lo: &DynRefExtendedLinOp,
        dt: f64,
        vb: &Vec<MatRef<f64>>,
        preconds: Option<&[Option<Box<dyn Precond<c64> + Send + 'p>>]>,
    ) -> Result<Mat<f64>, StepError> {
        self.try_apply_ext_with_preconds(a_lo, dt, vb, preconds)
    }

    fn try_apply_phi_k_precond<'p>(
        &mut self,
        a_lo: &dyn LinOp<f64>,
        dt: f64,
        v: MatRef<f64>,
        k: usize,
        preconds: Option<&[Option<Box<dyn Precond<c64> + Send + 'p>>]>,
    ) -> Result<Mat<f64>, StepError> {
        self.try_apply_phi_k_with_preconds(a_lo, dt, v, k, preconds)
    }
}

/// Generates a CRAM operator matrix exponential and phi-function evaluator.
///
/// Builds an [`OperatorCauchyExpm`] from the Chebyshev rational approximation
/// method (CRAM) poles and weights on the negative real axis. Orders 8 (4
/// upper-half-plane poles), 12 (6 upper-half-plane poles), and 16 (8
/// upper-half-plane poles) are supported.
///
/// # Arguments
///
/// * `order` - order of the CRAM approximation; must be 8, 12, or 16
/// * `options` - complex iterative linear solver options
///
/// # Panics
///
/// Panics if `order` is not 8, 12, or 16 or if `options.validate()` fails.
///
/// # References
///
/// * M. Pusa, "Rational approximations to the matrix exponential in burnup
///   calculations", Nuclear Science and Engineering 169(2) (2011) 155-167,
///   doi:10.13182/NSE10-81.
pub fn gen_cram_operator_expm<T>(
    order: usize,
    options: CauchySolverOptions,
) -> OperatorCauchyExpm<T>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    let (theta, alpha, alpha_0) = cram_poles_weights(order);
    OperatorCauchyExpm::new(theta.as_ref(), alpha.as_ref(), alpha_0, options)
}

/// Generates a parabolic contour operator matrix exponential and phi-function evaluator.
///
/// Builds an [`OperatorCauchyExpm`] whose $N/2$ upper-half-plane poles lie on
/// the parabolic contour
///
/// $$ z(\vartheta) = N \left( 0.1309 - 0.1194 \vartheta^2 + 0.25 i \vartheta \right) $$
///
/// evaluated at $\vartheta_j = \pi (2j - 1) / N$ for $j = 1, \ldots, N/2$, where
/// $N$ is `order`.
///
/// # Arguments
///
/// * `order` - number of quadrature points $N$; must be positive and even
/// * `options` - complex iterative linear solver options
///
/// # Panics
///
/// Panics if `order` is zero or odd, or if `options.validate()` fails.
pub fn gen_parabolic_operator_expm<T>(
    order: usize,
    options: CauchySolverOptions,
) -> OperatorCauchyExpm<T>
where
    T: RealField + Float + Send + Sync,
    Complex<T>: ComplexField<Real = T>,
{
    let (theta, alpha, alpha_0) = parabolic_poles_weights(order);
    OperatorCauchyExpm::new(theta.as_ref(), alpha.as_ref(), alpha_0, options)
}

#[cfg(test)]
mod test_matexp_operator_cauchy {
    use super::*;
    use crate::mat_utils::{dense_to_sprs, mat_mat_approx_eq};
    use crate::matexp_cauchy::{gen_cram_expm, gen_parabolic_expm};
    use crate::matexp_pade::{matexp, phi_ext};
    use crate::matexp_traits::DensePhikvEvaluator;
    use crate::ode_sys::get_fd_jac;
    use crate::test_common::{TestBatemanFdSys, gen_test_c};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn gen_test_a() -> Mat<f64> {
        mat![
            [-1.0e00, 0.0e+00, 0.0e+00],
            [1.0e00, -1.0e+02, 0.0e+00],
            [0.0e00, 1.0e+02, -1.0e-02],
        ]
    }

    /// Matrix-free 1D advection-diffusion finite-difference stencil operator
    /// (never forms a matrix) with homogeneous Dirichlet boundaries.
    #[derive(Debug)]
    struct AdvDiff1DStencil {
        n: usize,
        nu: f64,
        vel: f64,
        dx: f64,
        apply_calls: AtomicUsize,
    }

    impl AdvDiff1DStencil {
        fn new(n: usize, nu: f64, vel: f64, dx: f64) -> Self {
            Self {
                n,
                nu,
                vel,
                dx,
                apply_calls: AtomicUsize::new(0),
            }
        }

        fn to_dense(&self) -> Mat<f64> {
            let mut a = Mat::<f64>::zeros(self.n, self.n);
            let d = self.nu / (self.dx * self.dx);
            let adv = self.vel / self.dx;
            for i in 0..self.n {
                a[(i, i)] = -2.0 * d - adv;
                if i > 0 {
                    a[(i, i - 1)] = d + adv;
                }
                if i + 1 < self.n {
                    a[(i, i + 1)] = d;
                }
            }
            a
        }
    }

    impl LinOp<f64> for AdvDiff1DStencil {
        fn apply_scratch(&self, _rhs_ncols: usize, _par: Par) -> StackReq {
            StackReq::EMPTY
        }

        fn nrows(&self) -> usize {
            self.n
        }

        fn ncols(&self) -> usize {
            self.n
        }

        fn apply(
            &self,
            mut out: MatMut<'_, f64>,
            rhs: MatRef<'_, f64>,
            _par: Par,
            _stack: &mut MemStack,
        ) {
            self.apply_calls.fetch_add(1, Ordering::Relaxed);
            let d = self.nu / (self.dx * self.dx);
            let adv = self.vel / self.dx;
            for col in 0..rhs.ncols() {
                for i in 0..self.n {
                    let center = rhs[(i, col)];
                    let left = if i > 0 { rhs[(i - 1, col)] } else { 0.0 };
                    let right = if i + 1 < self.n {
                        rhs[(i + 1, col)]
                    } else {
                        0.0
                    };
                    out[(i, col)] = (-2.0 * d - adv) * center + (d + adv) * left + d * right;
                }
            }
        }

        fn conj_apply(
            &self,
            out: MatMut<'_, f64>,
            rhs: MatRef<'_, f64>,
            par: Par,
            stack: &mut MemStack,
        ) {
            self.apply(out, rhs, par, stack);
        }
    }

    #[test]
    fn test_complex_shifted_linop_apply_conj_and_zero_skip() {
        let stencil = AdvDiff1DStencil::new(5, 0.25, 0.5, 0.1);
        let dense_a = stencil.to_dense();
        let scale = 0.3;
        let gamma = c64::new(-2.5, 4.25);
        let op = ComplexShiftedLinOp::new(&stencil, scale, gamma);
        assert_eq!(op.scale(), scale);
        assert_eq!(op.gamma(), gamma);

        let explicit = Mat::from_fn(5, 5, |i, j| {
            let mut val = c64::new(scale * dense_a[(i, j)], 0.0);
            if i == j {
                val += gamma;
            }
            val
        });
        let explicit_conj = Mat::from_fn(5, 5, |i, j| explicit[(i, j)].conj());

        // Zero RHS skips inner operator calls completely
        let z_zero = Mat::<c64>::zeros(5, 2);
        let mut out_zero = Mat::<c64>::full(5, 2, c64::new(1.0, 1.0));
        let mut buf = MemBuffer::new(op.apply_scratch(2, Par::Seq));
        op.apply(
            out_zero.as_mut(),
            z_zero.as_ref(),
            Par::Seq,
            MemStack::new(&mut buf),
        );
        assert_eq!(stencil.apply_calls.load(Ordering::Relaxed), 0);
        assert_eq!(out_zero.norm_max(), 0.0);

        // Multi-column complex apply and conj_apply match explicit complex matrices
        let z = Mat::from_fn(5, 3, |i, j| {
            c64::new(((i + 2 * j + 1) as f64).sin(), ((3 * i + j) as f64).cos())
        });
        let mut out = Mat::<c64>::zeros(5, 3);
        let mut out_conj = Mat::<c64>::zeros(5, 3);
        let mut buf = MemBuffer::new(op.apply_scratch(3, Par::Seq));
        op.apply(out.as_mut(), z.as_ref(), Par::Seq, MemStack::new(&mut buf));
        op.conj_apply(
            out_conj.as_mut(),
            z.as_ref(),
            Par::Seq,
            MemStack::new(&mut buf),
        );
        let expected = explicit.as_ref() * z.as_ref();
        let expected_conj = explicit_conj.as_ref() * z.as_ref();
        assert!((out.as_ref() - expected.as_ref()).norm_max() < 1e-12);
        assert!((out_conj.as_ref() - expected_conj.as_ref()).norm_max() < 1e-12);

        // scale = 0 never invokes inner operator
        let calls_before = stencil.apply_calls.load(Ordering::Relaxed);
        let op_zero_scale = ComplexShiftedLinOp::new(&stencil, 0.0, gamma);
        let mut out_zs = Mat::<c64>::zeros(5, 3);
        op_zero_scale.apply(
            out_zs.as_mut(),
            z.as_ref(),
            Par::Seq,
            MemStack::new(&mut buf),
        );
        assert_eq!(stencil.apply_calls.load(Ordering::Relaxed), calls_before);
        let expected_zs = Scale(gamma) * z.as_ref();
        assert!((out_zs.as_ref() - expected_zs.as_ref()).norm_max() < 1e-14);

        // NaN input must not be swallowed as zero
        let mut z_nan = Mat::<c64>::zeros(5, 1);
        z_nan[(2, 0)] = c64::new(f64::NAN, 0.0);
        let mut out_nan = Mat::<c64>::zeros(5, 1);
        let mut buf1 = MemBuffer::new(op.apply_scratch(1, Par::Seq));
        op.apply(
            out_nan.as_mut(),
            z_nan.as_ref(),
            Par::Seq,
            MemStack::new(&mut buf1),
        );
        assert!(!is_all_finite_complex(out_nan.as_ref()));
    }

    #[test]
    fn test_operator_cauchy_cram_and_parabolic_match_dense_and_pade() {
        let a = gen_test_a();
        let dt = 1.0;
        let v0: Mat<f64> = mat![[1.0], [2.0], [3.0]];

        let dense_cram = gen_cram_expm::<f64>(16);
        let op_cram = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default());
        assert_eq!(op_cram.order(), 16);
        assert_eq!(op_cram.num_poles(), 8);

        // Single-column phi_k for k = 0..=3
        for k in 0..=3 {
            let pade_ref = phi_ext((Scale(dt) * a.as_ref()).as_ref(), k, Par::Seq) * v0.as_ref();
            let dense_ref = dense_cram.apply_phi_k(a.as_ref(), dt, v0.as_ref(), k, Par::Seq);
            let op_out = op_cram.try_apply_phi_k(&a, dt, v0.as_ref(), k).unwrap();
            mat_mat_approx_eq(op_out.as_ref(), dense_ref.as_ref(), 1e-11);
            mat_mat_approx_eq(op_out.as_ref(), pade_ref.as_ref(), 1e-10);
        }

        // Multi-column v0 (recover full exp(dt*A) via identity)
        let ident = Mat::<f64>::identity(3, 3);
        let exp_op = op_cram
            .try_matexp_apply(&a, dt, ident.as_ref())
            .unwrap();
        let exp_pade = matexp(a.as_ref(), dt, Par::Seq);
        mat_mat_approx_eq(exp_op.as_ref(), exp_pade.as_ref(), 1e-11);

        // Multi-RHS linear combination with ks = [0, 1, 2] and ks = [1, 0]
        let v1: Mat<f64> = mat![[1.1], [2.1], [3.1]];
        let v2: Mat<f64> = mat![[1.2], [2.2], [3.2]];
        let vb = vec![v0.as_ref(), v1.as_ref(), v2.as_ref()];
        let expected = phi_ext((Scale(dt) * a.as_ref()).as_ref(), 0, Par::Seq) * v0.as_ref()
            + phi_ext((Scale(dt) * a.as_ref()).as_ref(), 1, Par::Seq) * v1.as_ref()
            + phi_ext((Scale(dt) * a.as_ref()).as_ref(), 2, Par::Seq) * v2.as_ref();
        let out = op_cram.try_apply_phi_k_v(&a, dt, &vb, &[0, 1, 2]).unwrap();
        mat_mat_approx_eq(out.as_ref(), expected.as_ref(), 1e-10);

        let expected_rev = phi_ext((Scale(dt) * a.as_ref()).as_ref(), 1, Par::Seq) * v1.as_ref()
            + phi_ext((Scale(dt) * a.as_ref()).as_ref(), 0, Par::Seq) * v0.as_ref();
        let out_rev = op_cram
            .try_apply_phi_k_v(&a, dt, &[v1.as_ref(), v0.as_ref()], &[1, 0])
            .unwrap();
        mat_mat_approx_eq(out_rev.as_ref(), expected_rev.as_ref(), 1e-10);

        // CRAM order 8 (4 upper-half-plane poles)
        let dense_cram8 = gen_cram_expm::<f64>(8);
        let op_cram8 = gen_cram_operator_expm::<f64>(8, CauchySolverOptions::default());
        assert_eq!(op_cram8.order(), 8);
        assert_eq!(op_cram8.num_poles(), 4);
        for k in 0..=3 {
            let dense_ref = dense_cram8.apply_phi_k(a.as_ref(), dt, v0.as_ref(), k, Par::Seq);
            let op_out = op_cram8.try_apply_phi_k(&a, dt, v0.as_ref(), k).unwrap();
            mat_mat_approx_eq(op_out.as_ref(), dense_ref.as_ref(), 1e-11);
        }
        let pade_exp_v = phi_ext((Scale(dt) * a.as_ref()).as_ref(), 0, Par::Seq) * v0.as_ref();
        let cram8_exp_v = op_cram8.try_matexp_apply(&a, dt, v0.as_ref()).unwrap();
        mat_mat_approx_eq(cram8_exp_v.as_ref(), pade_exp_v.as_ref(), 1e-7);

        // CRAM order 12 (6 upper-half-plane poles)
        let dense_cram12 = gen_cram_expm::<f64>(12);
        let op_cram12 = gen_cram_operator_expm::<f64>(12, CauchySolverOptions::default());
        assert_eq!(op_cram12.order(), 12);
        assert_eq!(op_cram12.num_poles(), 6);
        for k in 0..=3 {
            let dense_ref = dense_cram12.apply_phi_k(a.as_ref(), dt, v0.as_ref(), k, Par::Seq);
            let op_out = op_cram12.try_apply_phi_k(&a, dt, v0.as_ref(), k).unwrap();
            mat_mat_approx_eq(op_out.as_ref(), dense_ref.as_ref(), 1e-11);
        }
        let cram12_exp_v = op_cram12.try_matexp_apply(&a, dt, v0.as_ref()).unwrap();
        mat_mat_approx_eq(cram12_exp_v.as_ref(), pade_exp_v.as_ref(), 1e-11);

        // Parabolic contour order 32
        let dense_para = gen_parabolic_expm::<f64>(32);
        let op_para = gen_parabolic_operator_expm::<f64>(32, CauchySolverOptions::default());
        for k in 0..=3 {
            let dense_ref = dense_para.apply_phi_k(a.as_ref(), dt, v0.as_ref(), k, Par::Seq);
            let op_out = op_para.try_apply_phi_k(&a, dt, v0.as_ref(), k).unwrap();
            mat_mat_approx_eq(op_out.as_ref(), dense_ref.as_ref(), 1e-9);
        }
    }

    #[test]
    fn test_operator_cauchy_f32_and_edge_cases() {
        let a64 = gen_test_a();
        let a32: Mat<f32> = Mat::from_fn(3, 3, |i, j| a64[(i, j)] as f32);
        let v32: Mat<f32> = mat![[1.0f32], [2.0], [3.0]];
        let expected = phi_ext(a64.as_ref(), 1, Par::Seq) * mat![[1.0], [2.0], [3.0]];

        // Unpreconditioned f32 solve (rtol appropriate for c32 rounding floor)
        let opts = CauchySolverOptions::default().with_rtol(1e-5);
        let cram32 = gen_cram_operator_expm::<f32>(16, opts);
        let out32 = cram32.try_apply_phi_k(&a32, 1.0, v32.as_ref(), 1).unwrap();
        for i in 0..3 {
            assert!((out32[(i, 0)] as f64 - expected[(i, 0)]).abs() < 1e-4);
        }

        // Preconditioned f32 solve achieves tighter rtol
        let mut cram32_pre = gen_cram_operator_expm::<f32>(
            16,
            CauchySolverOptions::default().with_rtol(1e-6),
        )
        .with_precond_builder(ProbedDiagonalPrecondBuilder::new());
        cram32_pre.try_prepare(&a32, 1.0, None).unwrap();
        let out32_pre = cram32_pre
            .try_apply_phi_k(&a32, 1.0, v32.as_ref(), 1)
            .unwrap();
        for i in 0..3 {
            assert!((out32_pre[(i, 0)] as f64 - expected[(i, 0)]).abs() < 1e-4);
        }

        // dt == 0.0 gives exact sum_j v_j / k_j!
        let cram = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default());
        let v0 = mat![[2.0], [4.0], [6.0]];
        let v2 = mat![[1.0], [2.0], [3.0]];
        let out_dt0 = cram
            .try_apply_phi_k_v(&a64, 0.0, &[v0.as_ref(), v2.as_ref()], &[0, 2])
            .unwrap();
        let expected_dt0 = v0.as_ref() + Scale(0.5) * v2.as_ref();
        mat_mat_approx_eq(out_dt0.as_ref(), expected_dt0.as_ref(), 1e-14);

        // Zero RHS vector returns exact zero
        let zero_v = Mat::<f64>::zeros(3, 1);
        let out_zero = cram.try_apply_phi_k(&a64, 1.0, zero_v.as_ref(), 1).unwrap();
        assert_eq!(out_zero.norm_max(), 0.0);

        // Empty 0x0 operator
        let empty_a = Mat::<f64>::zeros(0, 0);
        let empty_v = Mat::<f64>::zeros(0, 1);
        let out_empty = cram
            .try_apply_phi_k(&empty_a, 1.0, empty_v.as_ref(), 0)
            .unwrap();
        assert_eq!(out_empty.shape(), (0, 1));
    }

    #[test]
    fn test_operator_cauchy_matrix_free_stencil_and_fd_jac() {
        // Matrix-free 1D advection-diffusion stencil
        let stencil = AdvDiff1DStencil::new(20, 0.1, 0.4, 0.05);
        let dense_a = stencil.to_dense();
        let dt = 0.05;
        let v0 = Mat::from_fn(20, 1, |i, _| ((i + 1) as f64 * 0.3).sin());
        let v1 = Mat::from_fn(20, 1, |i, _| ((i + 1) as f64 * 0.5).cos());

        let mut op_cram = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default())
            .with_precond_builder(ProbedDiagonalPrecondBuilder::new());
        op_cram.try_prepare(&stencil, dt, None).unwrap();
        assert!(op_cram.has_cached_preconditioners());

        let op_out = op_cram
            .try_apply_phi_k_v(&stencil, dt, &[v0.as_ref(), v1.as_ref()], &[0, 1])
            .unwrap();
        let expected = phi_ext((Scale(dt) * dense_a.as_ref()).as_ref(), 0, Par::Seq) * v0.as_ref()
            + phi_ext((Scale(dt) * dense_a.as_ref()).as_ref(), 1, Par::Seq) * v1.as_ref();
        mat_mat_approx_eq(op_out.as_ref(), expected.as_ref(), 1e-10);

        // Matrix-free FdJacLinOp on linear Bateman ODE system
        let sys = TestBatemanFdSys::new();
        let y0 = mat![[1.0], [0.5], [0.2]];
        let fd_jac = get_fd_jac(&sys, 0.0, y0.as_ref());
        let fd_out = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default())
            .try_matexp_apply(&fd_jac, 0.5, y0.as_ref())
            .unwrap();
        let dense_bateman = mat![
            [-1.0e-3, 1.0e1, 0.0],
            [0.0, -1.0e1, 1.0e-1],
            [0.0, 0.0, -1.0e-1],
        ];
        let ref_bateman = matexp(dense_bateman.as_ref(), 0.5, Par::Seq) * y0.as_ref();
        mat_mat_approx_eq(fd_out.as_ref(), ref_bateman.as_ref(), 1e-6);
    }

    #[test]
    fn test_operator_cauchy_all_linear_solvers() {
        let stencil = AdvDiff1DStencil::new(25, 0.05, 0.2, 0.1);
        let dense_a = stencil.to_dense();
        let sprs_a = dense_to_sprs(dense_a.as_ref());
        let dt = 0.2;
        let v0 = Mat::from_fn(25, 1, |i, _| ((i + 1) as f64 * 0.25).sin() + 0.5);
        let reference = phi_ext((Scale(dt) * dense_a.as_ref()).as_ref(), 1, Par::Seq) * v0.as_ref();

        for solver in [
            CauchyLinearSolver::Gmres,
            CauchyLinearSolver::RestartedGmres {
                max_iter_inner: 15,
                max_iter_outer: 20,
            },
            CauchyLinearSolver::BiCgStab,
        ] {
            let opts = CauchySolverOptions::default()
                .with_solver(solver)
                .with_rtol(1e-12)
                .with_max_iters(200);
            // Unpreconditioned
            let eval = gen_cram_operator_expm::<f64>(16, opts);
            let out = eval.try_apply_phi_k(&sprs_a, dt, v0.as_ref(), 1).unwrap();
            mat_mat_approx_eq(out.as_ref(), reference.as_ref(), 1e-9);

            // Right-preconditioned with DiagonalComplexPrecondBuilder
            let mut eval_pre = gen_cram_operator_expm::<f64>(16, opts)
                .with_precond_builder(DiagonalComplexPrecondBuilder::from_sparse(sprs_a.as_ref()));
            eval_pre.try_prepare(&sprs_a, dt, None).unwrap();
            let out_pre = eval_pre
                .try_apply_phi_k(&sprs_a, dt, v0.as_ref(), 1)
                .unwrap();
            mat_mat_approx_eq(out_pre.as_ref(), reference.as_ref(), 1e-9);
        }
    }

    #[test]
    fn test_preconditioning_reduces_iterations_and_reuses_cache() {
        // Stiff diagonal operator: exact complex Jacobi preconditioner converges in 1 iteration,
        // while unpreconditioned GMRES fails with max_iters = 1.
        let diag = faer::col![-1.0_f64, -1.0e4, -1.0e2, -1.0e6];
        let op = diag.clone().into_diagonal();
        let v0 = mat![[1.0], [2.0], [3.0], [4.0]];
        let dt = 0.5;
        let expected = Mat::from_fn(4, 1, |i, _| (dt * diag[i]).exp() * v0[(i, 0)]);

        let one_iter = CauchySolverOptions::default()
            .with_max_iters(1)
            .with_rtol(1e-12);

        // Fails unpreconditioned with 1-iteration budget
        let unpre = gen_cram_operator_expm::<f64>(16, one_iter);
        let err = unpre.try_matexp_apply(&op, dt, v0.as_ref()).unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);

        // Succeeds in 1 iteration with exact complex Jacobi preconditioner, and
        // caches preconditioners built once in try_prepare across multiple apply calls.
        let build_calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&build_calls);
        let diag_cloned = diag.clone();
        let mut pre = gen_cram_operator_expm::<f64>(16, one_iter).with_precond_fn(
            move |_a, _state, scale, gamma| {
                counter.fetch_add(1, Ordering::Relaxed);
                let inv = diag_cloned.map(|d| c64::new(1.0, 0.0) / (gamma + c64::new(scale * *d, 0.0)));
                Ok(Some(Box::new(inv.into_diagonal())))
            },
        );
        pre.try_prepare(&op, dt, None).unwrap();
        assert_eq!(build_calls.load(Ordering::Relaxed), pre.num_poles());

        let out1 = pre.try_matexp_apply(&op, dt, v0.as_ref()).unwrap();
        let out2 = pre.try_apply_phi_k(&op, dt, v0.as_ref(), 1).unwrap();
        assert_eq!(
            build_calls.load(Ordering::Relaxed),
            pre.num_poles(),
            "cached preconditioners must be reused without rebuilding"
        );
        mat_mat_approx_eq(out1.as_ref(), expected.as_ref(), 1e-11);
        assert!(is_all_finite_real(out2.as_ref()));
    }

    #[test]
    fn test_preconditioner_errors_shapes_and_none_fallback() {
        let a = Mat::<f64>::identity(2, 2);
        let v0 = mat![[1.0], [2.0]];

        // Ok(None) falls back to unpreconditioned solve cleanly
        let mut none_eval = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default())
            .with_precond_fn(|_, _, _, _| Ok(None));
        none_eval.try_prepare(&a, 0.1, None).unwrap();
        let out = none_eval.try_matexp_apply(&a, 0.1, v0.as_ref()).unwrap();
        let expected = Scale((0.1_f64).exp()) * v0.as_ref();
        mat_mat_approx_eq(out.as_ref(), expected.as_ref(), 1e-11);

        // Setup error propagates unchanged
        let mut err_eval = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default())
            .with_precond_fn(|_, _, _, _| {
                Err(StepError {
                    error_code: 42,
                    msg: "complex preconditioner setup failed".into(),
                })
            });
        let err = err_eval.try_prepare(&a, 0.1, None).unwrap_err();
        assert_eq!(err.error_code, 42);
        assert_eq!(err.msg, "complex preconditioner setup failed");

        // Wrong preconditioner shape rejected with INVALID_INPUT
        let mut bad_shape = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default())
            .with_precond_fn(|_, _, _, _| Ok(Some(Box::new(IdentityPrecond { dim: 3 }))));
        let err = bad_shape.try_prepare(&a, 0.1, None).unwrap_err();
        assert_eq!(err.error_code, INVALID_INPUT);
        assert!(err.msg.contains("3x3; expected 2x2"));
    }

    #[test]
    fn test_right_preconditioning_tracks_true_residual() {
        // Mirrors newton.rs::right_preconditioning_tracks_true_residual in complex arithmetic.
        let ident = IdentityPrecond { dim: 2 };
        let rhs = mat![[c64::new(1.0, 0.5)], [c64::new(-0.5, 1.0)]];

        // Singular right preconditioner breaks down instead of falsely converging
        let singular = faer::col![c64::new(1.0, 0.0), c64::new(0.0, 0.0)].into_diagonal();
        let opts = CauchySolverOptions::default().with_max_iters(5);
        let mut sol = Mat::<c64>::zeros(2, 1);
        let err = solve_complex_linear_system(
            &ident,
            rhs.as_ref(),
            sol.as_mut(),
            Some(&singular),
            &opts,
        )
        .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);
        assert!(err.msg.contains("broke down"));

        // Badly scaled right preconditioner on A = diag(1+i, 1e6*(1-i))
        let a_diag =
            faer::col![c64::new(1.0, 1.0), c64::new(1e6, -1e6)].into_diagonal();
        let bad_mr =
            faer::col![c64::new(1.0, 0.0), c64::new(1e-9, 0.0)].into_diagonal();
        let expected = mat![
            [rhs[(0, 0)] / c64::new(1.0, 1.0)],
            [rhs[(1, 0)] / c64::new(1e6, -1e6)],
        ];

        // 1 iteration must be rejected because true residual is still large
        let one_iter = CauchySolverOptions::default()
            .with_max_iters(1)
            .with_rtol(1e-10);
        let mut sol = Mat::<c64>::zeros(2, 1);
        let err = solve_complex_linear_system(
            &a_diag,
            rhs.as_ref(),
            sol.as_mut(),
            Some(&bad_mr),
            &one_iter,
        )
        .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);

        // 2 iterations converge to true solution
        let two_iters = CauchySolverOptions::default()
            .with_max_iters(2)
            .with_rtol(1e-10);
        let mut sol = Mat::<c64>::zeros(2, 1);
        let (res_norm, iters) = solve_complex_linear_system(
            &a_diag,
            rhs.as_ref(),
            sol.as_mut(),
            Some(&bad_mr),
            &two_iters,
        )
        .unwrap();
        assert_eq!(iters, 2);
        assert!(res_norm <= two_iters.rtol * rhs.norm_l2());
        assert!((sol.as_ref() - expected.as_ref()).norm_l2() < 1e-12);
    }

    #[test]
    fn test_operator_cauchy_parallelism_agreement() {
        let (a, v0) = gen_test_c(30);
        let dt = 0.1;

        let seq_opts = CauchySolverOptions::default()
            .with_pole_parallel(false)
            .with_solve_par(Par::Seq);
        let seq = gen_cram_operator_expm::<f64>(16, seq_opts)
            .try_apply_phi_k(&a, dt, v0.as_ref(), 1)
            .unwrap();

        for (pole_par, solve_par) in [
            (true, Par::Seq),
            (true, Par::rayon(2)),
            (false, Par::rayon(2)),
        ] {
            let opts = CauchySolverOptions::default()
                .with_pole_parallel(pole_par)
                .with_solve_par(solve_par);
            let out = gen_cram_operator_expm::<f64>(16, opts)
                .try_apply_phi_k(&a, dt, v0.as_ref(), 1)
                .unwrap();
            mat_mat_approx_eq(seq.as_ref(), out.as_ref(), 1e-11);
        }
    }

    #[test]
    fn test_linop_phikv_evaluator_extended_and_tau_scaling() {
        let a = gen_test_a();
        let n = a.nrows();
        let v0 = mat![[1.0], [0.5], [2.0]];
        let v1 = mat![[0.3], [-0.4], [0.8]];
        let v2 = mat![[-0.2], [0.7], [0.1]];
        let vb = vec![v0.as_ref(), v1.as_ref(), v2.as_ref()];

        let mut eval = gen_cram_operator_expm::<f64>(16, CauchySolverOptions::default());

        // Case 1: t = dt in DynRefExtendedLinOp, tau = 1.0 (standard integrator call)
        let dt = 0.6;
        let ext = DynRefExtendedLinOp::new(dt, &a, &vb);
        eval.apply_prepare(&a, dt, v0.as_ref(), 2, Some((&ext, &vb)));
        let out = eval.apply_phi_k_v(&ext, 1.0, &vb);
        let mut expected = Mat::<f64>::zeros(n, 1);
        for (j, v) in vb.iter().enumerate() {
            expected += phi_ext((Scale(dt) * a.as_ref()).as_ref(), j, Par::Seq) * *v;
        }
        mat_mat_approx_eq(out.as_ref(), expected.as_ref(), 1e-10);

        // Case 2: non-unit tau (e.g. tau = 0.5, t = 0.8 => sum_j tau^j * phi_j(tau * t * A) v_j)
        let t_inner = 0.8;
        let tau = 0.5;
        let ext2 = DynRefExtendedLinOp::new(t_inner, &a, &vb);
        let out2 = eval.apply_phi_k_v(&ext2, tau, &vb);
        let mut expected2 = Mat::<f64>::zeros(n, 1);
        for (j, v) in vb.iter().enumerate() {
            expected2 += Scale(tau.powi(j as i32))
                * phi_ext((Scale(tau * t_inner) * a.as_ref()).as_ref(), j, Par::Seq)
                * *v;
        }
        mat_mat_approx_eq(out2.as_ref(), expected2.as_ref(), 1e-10);
    }
}
