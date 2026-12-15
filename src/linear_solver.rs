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
//! Linear solvers for Newton corrections and explicit-stage mass solves.
//!
//! The implicit integrator owns its solver. Both [`GmresSolver`] (default)
//! and [`BicgstabSolver`] support a stateful right [`PreconditionerProvider`].
//! Other backends can use their own preconditioning and factorization APIs.
mod bicgstab;
mod gmres;

pub use bicgstab::BicgstabSolver;
pub use gmres::GmresSolver;

pub use crate::ode_sys::Shift;
use crate::ode_sys::StepError;
use faer::Par;
use faer::dyn_stack::{MemStack, StackReq};
use faer::matrix_free::{LinOp, Precond};
use faer::prelude::*;

// faer-gmres 0.7 and faer's BiCGSTAB take sized operators by value. This
// adapter borrows a trait object without copying the operator or its factors.
#[derive(Debug)]
struct LinOpRef<'a, O: ?Sized>(&'a O);

impl<O: LinOp<f64> + ?Sized> LinOp<f64> for LinOpRef<'_, O> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }
    fn ncols(&self) -> usize {
        self.0.ncols()
    }
    fn apply_scratch(&self, cols: usize, par: Par) -> StackReq {
        self.0.apply_scratch(cols, par)
    }
    fn apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        self.0.apply(out, rhs, par, stack);
    }
    fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        self.0.conj_apply(out, rhs, par, stack);
    }
}

impl<O: Precond<f64> + ?Sized> Precond<f64> for LinOpRef<'_, O> {}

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
}

/// Borrowed description of `W` for one solve. Use `w_op` for matvecs and
/// `shift`, `t`, and `x` to assemble a problem-specific approximation.
#[derive(Clone, Copy, Debug)]
pub struct LinearSystem<'a> {
    /// Actual operator `W = shift.mass * M + shift.jacobian * J`.
    pub w_op: &'a dyn LinOp<f64>,
    /// Evaluation time.
    pub t: f64,
    /// Linearization state, not the solution of the linear system.
    pub x: MatRef<'a, f64>,
    /// Signed coefficients of the operator.
    pub shift: Shift,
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
/// each request; a matching shift alone need not imply the same operator.
/// `'a` bounds data retained by the backend, independently of each solve's
/// short-lived `LinearSystem`. Backends without borrowed state can implement
/// `LinearSolver<'_>`.
pub trait LinearSolver<'a> {
    /// Solve `lin_sys.w_op * solution = rhs`. The stepper supplies a zero
    /// initial guess. Return an error if the convergence target is not met.
    fn solve(
        &mut self,
        lin_sys: LinearSystem<'_>,
        rhs: MatRef<'_, f64>,
        solution: MatMut<'_, f64>,
        options: &LinearSolverOptions,
    ) -> Result<LinearSolveStats, StepError>;

    /// Replace or remove the right preconditioner without changing the algorithm.
    /// Backends that do not support external providers reject the request.
    fn set_precond(
        &mut self,
        _provider: Option<Box<dyn PreconditionerProvider + 'a>>,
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
/// depends only on the shift for fixed rates. Reuse it across SDIRK stages:
///
/// ```
/// use faer::{Col, diag::Diag, matrix_free::Precond};
/// use ormatex::linear_solver::{LinearSystem, PreconditionerProvider, Shift};
/// use ormatex::ode_sys::StepError;
///
/// struct Jacobi<'a> {
///     rates: &'a Col<f64>,
///     cached: Option<(Shift, Diag<f64>)>,
/// }
/// impl PreconditionerProvider for Jacobi<'_> {
///     fn prepare(&mut self, lin_sys: LinearSystem<'_>)
///         -> Result<Option<&dyn Precond<f64>>, StepError>
///     {
///         let shift = lin_sys.shift;
///         if self.cached.as_ref().map(|(s, _)| *s) != Some(shift) {
///             let inv = self.rates.map(|rate| (shift.mass - shift.jacobian * rate).recip());
///             if inv.as_ref().iter().any(|v| !v.is_finite() || *v == 0.0) {
///                 return Err(StepError { error_code: 2, msg: "invalid Jacobi diagonal".into() });
///             }
///             self.cached = Some((shift, inv.into_diagonal()));
///         }
///         Ok(self.cached.as_ref().map(|(_, p)| p as &dyn Precond<f64>))
///     }
///     fn reset(&mut self) { self.cached = None; }
/// }
/// ```
pub trait PreconditionerProvider {
    /// Called once per linear solve. Return a fixed, nonsingular, linear
    /// approximation to `W^-1` for right preconditioning, or `None` to skip
    /// preconditioning for this request. The provider owns the returned object,
    /// which must remain fixed throughout this linear solve.
    fn prepare(
        &mut self,
        lin_sys: LinearSystem<'_>,
    ) -> Result<Option<&dyn Precond<f64>>, StepError>;

    /// Invalidate cached factors on reset.
    fn reset(&mut self) {}
}

/// Use an existing inverse action for every solve without additional setup.
pub struct FixedPrecond<P>(pub P);

impl<P: Precond<f64>> PreconditionerProvider for FixedPrecond<P> {
    fn prepare(&mut self, _: LinearSystem<'_>) -> Result<Option<&dyn Precond<f64>>, StepError> {
        Ok(Some(&self.0))
    }
}

/// Validate the solve before setup and borrow the inverse action for this solve only.
fn prepare_precond<'a>(
    provider: &'a mut Option<Box<dyn PreconditionerProvider + '_>>,
    lin_sys: LinearSystem<'_>,
    rhs: MatRef<'_, f64>,
    solution: MatRef<'_, f64>,
    options: &LinearSolverOptions,
) -> Result<Option<&'a dyn Precond<f64>>, StepError> {
    options.validate().map_err(|msg| StepError {
        error_code: 5,
        msg: msg.into(),
    })?;
    lin_sys.validate_shape(rhs, solution)?;
    let Some(provider) = provider else {
        return Ok(None);
    };
    let precond = provider.prepare(lin_sys)?;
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

impl LinearSystem<'_> {
    pub(crate) fn validate_shape(
        &self,
        rhs: MatRef<'_, f64>,
        solution: MatRef<'_, f64>,
    ) -> Result<(), StepError> {
        let n = rhs.nrows();
        if rhs.ncols() != 1
            || solution.shape() != rhs.shape()
            || self.x.shape() != rhs.shape()
            || self.w_op.nrows() != n
            || self.w_op.ncols() != n
        {
            return Err(StepError {
                error_code: 5,
                msg: "linear system requires a square operator and a matching column vector".into(),
            });
        }
        Ok(())
    }
}
