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
//! Linear solvers for Newton corrections, mass solves and complex PFD poles.
//!
//! The implicit integrator or PFD evaluator owns its solver. Both [`GmresSolver`] (default)
//! and [`BicgstabSolver`] support a stateful right [`PreconditionerProvider`].
//! Other backends can use their own preconditioning and factorization APIs.
mod bicgstab;
mod gmres;
mod sparse_lu;

pub use bicgstab::BicgstabSolver;
pub use gmres::GmresSolver;
pub use sparse_lu::SparseLuPrecond;

use crate::ode_sys::StepError;
pub use crate::ode_sys::WopCoeffs;
use faer::Par;
use faer::dyn_stack::{MemStack, StackReq};
use faer::matrix_free::{LinOp, Precond};
use faer::prelude::*;
use faer_traits::ComplexField;

pub(crate) const LINEAR_FAILURE: usize = 2;

// faer-gmres 0.7 and faer's BiCGSTAB take sized operators by value. This
// adapter borrows a trait object without copying the operator or its factors.
#[derive(Debug)]
struct LinOpRef<'a, O: ?Sized>(&'a O);

impl<T: ComplexField, O: LinOp<T> + ?Sized> LinOp<T> for LinOpRef<'_, O> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }
    fn ncols(&self) -> usize {
        self.0.ncols()
    }
    fn apply_scratch(&self, cols: usize, par: Par) -> StackReq {
        self.0.apply_scratch(cols, par)
    }
    fn apply(&self, out: MatMut<T>, rhs: MatRef<T>, par: Par, stack: &mut MemStack) {
        self.0.apply(out, rhs, par, stack);
    }
    fn conj_apply(&self, out: MatMut<T>, rhs: MatRef<T>, par: Par, stack: &mut MemStack) {
        self.0.conj_apply(out, rhs, par, stack);
    }
}

impl<T: ComplexField, O: Precond<T> + ?Sized> Precond<T> for LinOpRef<'_, O> {}

/// The role of a linear solve within the integration method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearSolveKind {
    /// Newton correction. Iterations start at one for each nonlinear solve.
    Newton {
        /// Current Newton iteration.
        iteration: usize,
    },
    /// Explicit stage of a DIRK scheme with a non-identity mass matrix.
    Mass,
    /// One complex shifted system in a partial fraction decomposition.
    Pfd {
        /// Zero-based index in the evaluator's upper-half-plane pole table.
        pole_index: usize,
    },
}

/// Represents linear systems of the form $W z = b$.
/// The $W$ operator combines signed coefficients for the mass matrix
/// and RHS Jacobian like $W = a M + b J$.
#[derive(Clone, Copy, Debug)]
pub struct LinearSystemWop<'a, T: ComplexField = f64> {
    /// Actual operator `W = wop_coeffs.mass * M + wop_coeffs.jacobian * J`.
    pub wop: &'a dyn LinOp<T>,
    /// Evaluation time, meaningful only when a linearization is available.
    pub t: f64,
    /// Linearization state.
    pub x: MatRef<'a, f64>,
    /// Signed coefficients of the operator.
    pub wop_coeffs: WopCoeffs<T>,
    /// Why this solve was requested.
    pub kind: LinearSolveKind,
}

/// Linear convergence target `max(atol, rtol * ||rhs||_2)` and iteration budget.
#[derive(Clone, Copy, Debug)]
pub struct LinearSolverOptions {
    /// Absolute residual tolerance.
    pub atol: f64,
    /// Residual tolerance relative to the right-hand side.
    pub rtol: f64,
    /// Maximum iterations per linear system.
    pub max_iters: usize,
}

impl Default for LinearSolverOptions {
    fn default() -> Self {
        Self {
            atol: 0.0,
            rtol: 1e-8,
            max_iters: 1000,
        }
    }
}

impl LinearSolverOptions {
    /// Absolute target for the unpreconditioned residual 2-norm.
    pub fn target(&self, rhs_norm: f64) -> f64 {
        self.atol.max(self.rtol * rhs_norm)
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if !self.atol.is_finite()
            || self.atol < 0.0
            || !self.rtol.is_finite()
            || self.rtol < 0.0
            || (self.atol == 0.0 && self.rtol == 0.0)
        {
            return Err(
                "linear tolerances must be finite and nonnegative, with at least one positive",
            );
        }
        if self.max_iters == 0 {
            return Err("linear max_iters must be positive");
        }
        Ok(())
    }
}

/// Statistics for a successful linear solve.
#[derive(Clone, Copy, Debug)]
pub struct LinearSolveStats {
    /// Number of linear iterations.
    pub iterations: usize,
    /// W-vector products in the solve, including initial residual evaluation.
    pub operator_products: usize,
    /// Unpreconditioned residual 2-norm.
    pub residual_norm: f64,
}

impl LinearSolveStats {
    /// Print the iteration count and unpreconditioned residual for one solve.
    pub fn print(&self) {
        println!("{self}");
    }
}

impl std::fmt::Display for LinearSolveStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Linear solve: {} iterations, {} W-vector products, residual norm {:.6e}",
            self.iterations, self.operator_products, self.residual_norm
        )
    }
}

/// A stateful linear backend shared by all stages of one integrator.
/// Calls can include retries of unaccepted steps. Validate cached data against
/// each request; matching W coefficients alone need not imply the same operator.
/// `'a` bounds data retained by the backend, independently of each solve's
/// short-lived `LinearSystemWop`. Backends without borrowed state can implement
/// `LinearSolver<'_>`.
pub trait LinearSolver<'a, T: ComplexField = f64> {
    /// Solve `wop_sys.wop * solution = rhs`. The stepper supplies a zero
    /// initial guess. Return an error if the convergence target is not met.
    fn solve(
        &mut self,
        wop_sys: LinearSystemWop<'_, T>,
        rhs: MatRef<'_, T>,
        solution: MatMut<'_, T>,
        options: &LinearSolverOptions,
    ) -> Result<LinearSolveStats, StepError>;

    /// Replace or remove the right preconditioner without changing the algorithm.
    /// Backends that do not support external providers reject the request.
    fn set_precond(
        &mut self,
        _provider: Option<Box<dyn PreconditionerProvider<T> + 'a>>,
    ) -> Result<(), StepError> {
        Err(StepError {
            error_code: 5,
            msg: "selected linear solver does not support external preconditioning".into(),
        })
    }

    /// Whether this backend requests provider setup for each linear solve.
    /// This is not a count of factorizations: a provider may reuse cached data.
    fn has_precond(&self) -> bool {
        false
    }

    /// Drop cached numerical state when the integrator is reset.
    fn reset(&mut self) {}
}

/// Setup policy for GMRES and BiCGSTAB. Store reusable factors here,
/// sharing immutable mesh or model data with the ODE system if needed.
///
/// For example, for `M = I` and `f_i = -rate_i * x_i`, the inverse diagonal
/// depends only on the W coefficients for fixed rates. Reuse it across SDIRK stages:
///
/// ```
/// use faer::{Col, diag::Diag, matrix_free::Precond};
/// use ormatex::linear_solver::{LinearSystemWop, PreconditionerProvider, WopCoeffs};
/// use ormatex::ode_sys::StepError;
///
/// struct Jacobi<'a> {
///     rates: &'a Col<f64>,
///     cached: Option<(WopCoeffs, Diag<f64>)>,
/// }
/// impl PreconditionerProvider for Jacobi<'_> {
///     fn prepare(&mut self, wop_sys: LinearSystemWop<'_>)
///         -> Result<Option<&dyn Precond<f64>>, StepError>
///     {
///         let wop_coeffs = wop_sys.wop_coeffs;
///         if self.cached.as_ref().map(|(coeffs, _)| *coeffs) != Some(wop_coeffs) {
///             let inv = self.rates.map(|rate| (wop_coeffs.mass - wop_coeffs.jacobian * rate).recip());
///             if inv.as_ref().iter().any(|v| !v.is_finite() || *v == 0.0) {
///                 return Err(StepError { error_code: 2, msg: "invalid Jacobi diagonal".into() });
///             }
///             self.cached = Some((wop_coeffs, inv.into_diagonal()));
///         }
///         Ok(self.cached.as_ref().map(|(_, p)| p as &dyn Precond<f64>))
///     }
///     fn reset(&mut self) { self.cached = None; }
/// }
/// ```
pub trait PreconditionerProvider<T: ComplexField = f64> {
    /// Called once per linear solve. Return a fixed, nonsingular, linear
    /// approximation to `W^-1` for right preconditioning, or `None` to skip
    /// preconditioning for this request. The provider owns the returned object,
    /// which must remain fixed throughout this linear solve.
    fn prepare(
        &mut self,
        wop_sys: LinearSystemWop<'_, T>,
    ) -> Result<Option<&dyn Precond<T>>, StepError>;

    /// Invalidate cached factors on reset.
    fn reset(&mut self) {}
}

/// Use an existing inverse action for every solve without additional setup.
pub struct FixedPrecond<P>(pub P);

impl<T: ComplexField, P: Precond<T>> PreconditionerProvider<T> for FixedPrecond<P> {
    fn prepare(&mut self, _: LinearSystemWop<'_, T>) -> Result<Option<&dyn Precond<T>>, StepError> {
        Ok(Some(&self.0))
    }
}

/// Validate the solve before setup and borrow the inverse action for this solve only.
fn prepare_precond<'a, T: ComplexField>(
    provider: &'a mut Option<Box<dyn PreconditionerProvider<T> + '_>>,
    wop_sys: LinearSystemWop<'_, T>,
    rhs: MatRef<'_, T>,
    solution: MatRef<'_, T>,
    options: &LinearSolverOptions,
) -> Result<Option<&'a dyn Precond<T>>, StepError> {
    options.validate().map_err(|msg| StepError {
        error_code: 5,
        msg: msg.into(),
    })?;
    wop_sys.validate_shape(rhs, solution)?;
    let Some(provider) = provider else {
        return Ok(None);
    };
    let precond = provider.prepare(wop_sys)?;
    let n = rhs.nrows();
    if let Some(p) = precond {
        if p.nrows() != n || p.ncols() != n {
            return Err(StepError {
                error_code: 5,
                msg: format!(
                    "preconditioner has shape {}x{}; expected {n}x{n}",
                    p.nrows(),
                    p.ncols()
                ),
            });
        }
    }
    Ok(precond)
}

impl<'a, T: ComplexField> LinearSystemWop<'a, T> {
    /// Time and real state at which the Jacobian was evaluated, if available.
    pub fn linearization(&self) -> Option<(f64, MatRef<'a, f64>)> {
        (self.x.ncols() != 0).then_some((self.t, self.x))
    }

    /// Common contract for integrator-initiated solves, including custom backends.
    pub(crate) fn solve_checked(
        self,
        solver: &mut dyn LinearSolver<'_, T>,
        rhs: MatRef<'_, T>,
        mut solution: MatMut<'_, T>,
        options: &LinearSolverOptions,
    ) -> Result<LinearSolveStats, StepError>
    where
        T: ComplexField<Real = f64>,
    {
        self.validate_shape(rhs, solution.as_ref())?;
        solution.fill(T::zero_impl());
        let stats = solver.solve(self, rhs, solution.as_mut(), options)?;
        if !stats.residual_norm.is_finite() || !solution.as_ref().is_all_finite() {
            return Err(StepError {
                error_code: 6,
                msg: "non-finite linear solve result".into(),
            });
        }
        let target = options.target(rhs.norm_l2());
        if stats.residual_norm < 0.0 || stats.residual_norm > target {
            return Err(StepError {
                error_code: LINEAR_FAILURE,
                msg: format!(
                    "linear residual {:.6e} outside tolerance {target:.6e}",
                    stats.residual_norm
                ),
            });
        }
        Ok(stats)
    }

    fn validate_shape(&self, rhs: MatRef<'_, T>, solution: MatRef<'_, T>) -> Result<(), StepError> {
        let n = rhs.nrows();
        if rhs.ncols() != 1
            || solution.shape() != rhs.shape()
            || (self.x.shape() != rhs.shape()
                && !(matches!(self.kind, LinearSolveKind::Pfd { .. }) && self.x.shape() == (n, 0)))
            || self.wop.nrows() != n
            || self.wop.ncols() != n
        {
            return Err(StepError {
                error_code: 5,
                msg: "linear system requires a square operator and a matching column vector".into(),
            });
        }
        Ok(())
    }
}
