/*
 * Copyright(c) 2025 UT-Battelle, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License")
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
//! Newton iteration with a configurable linear solver for implicit time integration.
//!
//! [`NewtonSolver::solve`] accepts a residual and its linearization.
//! [`NewtonSolver::solve_sys`] finds a root of an [`OdeSys`] right-hand side.
//! Enable residual backtracking with [`NewtonOptions::line_search`].
//!
//! # References
//!
//! * Knoll, D. A. and Keyes, D. E., "Jacobian-free Newton-Krylov methods: a survey
//!   of approaches and applications", J. Comput. Phys. 193(2) (2004) 357-397,
//!   doi:10.1016/j.jcp.2003.08.010
use crate::linear_solver::{
    GmresSolver, LinearSolveKind, LinearSolveStats, LinearSolver, LinearSolverOptions,
    LinearSystem, PreconditionerProvider,
};
use crate::ode_sys::{OdeSys, Shift, ShiftedLinOp, StepError};
use crate::solver_stats::ImplicitSolverStats;
use faer::prelude::*;
use std::time::Instant;

/// Parameters for residual-based backtracking along a Newton direction.
#[derive(Clone, Copy, Debug)]
pub struct BacktrackingOptions {
    /// Sufficient decrease coefficient in $(0, 1)$ (default: `1e-4`).
    pub sufficient_decrease: f64,
    /// Multiplier for the step length after rejection, in $(0, 1)$ (default: `0.5`).
    pub reduction_factor: f64,
    /// Maximum reductions after trying the full step (default: `20`).
    pub max_backtracks: usize,
}

impl Default for BacktrackingOptions {
    fn default() -> Self {
        Self {
            sufficient_decrease: 1e-4,
            reduction_factor: 0.5,
            max_backtracks: 20,
        }
    }
}

/// Stopping criteria and linear and nonlinear solver settings for Newton-Krylov.
#[derive(Clone, Copy, Debug)]
pub struct NewtonOptions {
    /// Absolute tolerance on the residual 2-norm (default: `1e-8`).
    pub residual_atol: f64,
    /// Tolerance relative to the initial residual 2-norm, in $[0, 1)$ (default: `0`).
    pub residual_rtol: f64,
    /// Relative step size at or below which an unconverged solve reports stagnation
    /// (default: `f64::EPSILON`). Uses infinity norms; zero only detects an unchanged state.
    pub step_tol: f64,
    /// Convergence settings for each Newton correction and explicit-stage mass solve.
    pub linear: LinearSolverOptions,
    /// Maximum accepted Newton updates (default: `50`). Zero checks only the initial state.
    pub max_iters: usize,
    /// Optional residual backtracking (default: `None`, which takes full steps).
    pub line_search: Option<BacktrackingOptions>,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            residual_atol: 1e-8,
            residual_rtol: 0.0,
            step_tol: f64::EPSILON,
            linear: LinearSolverOptions::default(),
            max_iters: 50,
            line_search: None,
        }
    }
}

impl NewtonOptions {
    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if !self.residual_atol.is_finite()
            || self.residual_atol < 0.0
            || !(0.0..1.0).contains(&self.residual_rtol)
            || (self.residual_atol == 0.0 && self.residual_rtol == 0.0)
        {
            return Err(
                "residual_atol must be finite and nonnegative, residual_rtol must be in [0, 1), and at least one must be positive",
            );
        }
        self.linear.validate()?;
        if !self.step_tol.is_finite() || self.step_tol < 0.0 {
            return Err("step_tol must be finite and nonnegative");
        }
        if let Some(search) = self.line_search {
            if !(0.0 < search.sufficient_decrease && search.sufficient_decrease < 1.0) {
                return Err("sufficient_decrease must be in (0, 1)");
            }
            if !(0.0 < search.reduction_factor && search.reduction_factor < 1.0) {
                return Err("reduction_factor must be in (0, 1)");
            }
        }
        Ok(())
    }
}

const ITERATION_LIMIT: usize = 1;
const LINEAR_FAILURE: usize = 2;
const LINE_SEARCH_FAILURE: usize = 3;
const STAGNATION: usize = 4;
const INVALID_INPUT: usize = 5;
const NONFINITE_VALUE: usize = 6;

fn newton_error(error_code: usize, msg: impl Into<String>) -> StepError {
    StepError {
        error_code,
        msg: msg.into(),
    }
}

/// Newton solver with a persistent linear backend. Defaults to GMRES.
pub struct NewtonSolver<'a> {
    options: NewtonOptions,
    linear_solver: Box<dyn LinearSolver<'a> + 'a>,
    pub(crate) stats: ImplicitSolverStats,
}

impl<'a> NewtonSolver<'a> {
    /// Create an unpreconditioned Newton-GMRES solver.
    pub fn new(options: NewtonOptions) -> Self {
        Self {
            options,
            linear_solver: Box::<GmresSolver>::default(),
            stats: ImplicitSolverStats::default(),
        }
    }

    /// Replace the backend, including any preconditioning state it owns.
    pub fn set_lin_solver(&mut self, solver: Box<dyn LinearSolver<'a> + 'a>) {
        self.linear_solver = solver;
    }

    /// Replace the current backend's provider without changing the backend.
    pub fn set_precond(
        &mut self,
        provider: Option<Box<dyn PreconditionerProvider + 'a>>,
    ) -> Result<(), StepError> {
        self.linear_solver.set_precond(provider)
    }

    /// Configure a standalone Newton solver with a custom linear backend.
    pub fn with_lin_solver(mut self, solver: impl LinearSolver<'a> + 'a) -> Self {
        self.set_lin_solver(Box::new(solver));
        self
    }

    /// Invalidate solver caches without changing the configuration.
    pub fn reset(&mut self) {
        self.linear_solver.reset();
    }

    /// Snapshot of all work, including failed attempts, since the last statistics reset.
    pub fn solver_stats(&self) -> ImplicitSolverStats {
        self.stats
    }

    /// Clear counters and timers, preserving solver configuration and caches.
    pub fn reset_solver_stats(&mut self) {
        self.stats = ImplicitSolverStats::default();
    }

    pub(crate) fn solve_linear(
        &mut self,
        lin_sys: LinearSystem<'_>,
        rhs: MatRef<'_, f64>,
        mut solution: MatMut<'_, f64>,
    ) -> Result<LinearSolveStats, StepError> {
        lin_sys.validate_shape(rhs, solution.as_ref())?;
        solution.fill(0.0);
        self.stats.linear_solves += 1;
        self.stats.mass_solves += usize::from(lin_sys.kind == LinearSolveKind::Mass);
        self.stats.preconditioner_requests += usize::from(self.linear_solver.has_precond());
        let clock = Instant::now();
        let result =
            self.linear_solver
                .solve(lin_sys, rhs, solution.as_mut(), &self.options.linear);
        self.stats.linear_solve_time += clock.elapsed();
        let stats = result.inspect_err(|_| self.stats.linear_failures += 1)?;
        self.stats.linear_iterations += stats.iterations;
        self.stats.operator_products += stats.operator_products;
        if !stats.residual_norm.is_finite() || !solution.as_ref().is_all_finite() {
            self.stats.linear_failures += 1;
            return Err(newton_error(
                NONFINITE_VALUE,
                "non-finite linear solve result",
            ));
        }
        let target = self.options.linear.target(rhs.norm_l2());
        if stats.residual_norm < 0.0 || stats.residual_norm > target {
            self.stats.linear_failures += 1;
            return Err(newton_error(
                LINEAR_FAILURE,
                format!(
                    "linear residual {:.6e} outside tolerance {target:.6e}",
                    stats.residual_norm
                ),
            ));
        }
        Ok(stats)
    }

    /// Solve `f(t, x) = 0` with the specified search operator. Use
    /// [`Shift::JACOBIAN`] for an ordinary Newton direction. Other shifts may
    /// produce a non-descent direction for backtracking.
    pub fn solve_sys(
        &mut self,
        sys: &dyn OdeSys,
        t: f64,
        x0: MatRef<'_, f64>,
        shift: Shift,
    ) -> Result<Mat<f64>, StepError> {
        let mass = if shift.mass == 0.0 {
            None
        } else {
            sys.fmass(t)
        };
        self.solve(
            t,
            x0,
            |t, x| sys.frhs(t, x),
            |t, x| ShiftedLinOp::new(sys.fjac(t, x), mass.as_deref(), shift),
        )
    }

    /// Solves $G(x) = 0$ with a user-supplied linearization.
    ///
    /// The linear backend solves $W a = G(x)$ for the Newton correction $a$. The full step is
    /// $x - a$. With backtracking enabled, trial states $x - \alpha a$ must be finite
    /// and either meet the residual tolerance or have residual norm at most
    /// $(1 - c\alpha)\Vert G(x)\Vert_2$, where $c$ is the sufficient decrease
    /// coefficient. The acceptance test uses the actual nonlinear residual.
    ///
    /// Success requires $\Vert G(x)\Vert_2 \le \max(\mathrm{atol},
    /// \mathrm{rtol}\Vert G(x_0)\Vert_2)$. The residual is checked at the initial
    /// state and after each accepted update. A small step alone indicates stagnation.
    ///
    /// # Arguments
    ///
    /// * `t` - time passed to `gf` and `make_w_op`
    /// * `x0` - initial guess, an $n \times 1$ column
    /// * `gf` - residual function, `gf(t, x)` returns $G(x)$ with the same shape as `x`
    /// * `make_w_op` - constructs the Newton operator $W$ at $(t, x)$
    pub fn solve<'jac>(
        &mut self,
        t: f64,
        x0: MatRef<'_, f64>,
        gf: impl Fn(f64, MatRef<'_, f64>) -> Mat<f64>,
        make_w_op: impl Fn(f64, MatRef<'_, f64>) -> ShiftedLinOp<'jac>,
    ) -> Result<Mat<f64>, StepError> {
        let options = self.options;
        options
            .validate()
            .map_err(|msg| newton_error(INVALID_INPUT, msg))?;
        if x0.ncols() != 1 {
            return Err(newton_error(
                INVALID_INPUT,
                "Newton initial state must be a column vector",
            ));
        }
        if !x0.is_all_finite() {
            return Err(newton_error(
                NONFINITE_VALUE,
                "Newton initial state is not finite",
            ));
        }

        self.stats.nonlinear_solves += 1;
        let evaluate = |x: MatRef<'_, f64>, stats: &mut ImplicitSolverStats| {
            stats.residual_evaluations += 1;
            let residual = gf(t, x);
            if residual.nrows() != x.nrows() || residual.ncols() != x.ncols() {
                return Err(newton_error(
                    INVALID_INPUT,
                    "Newton residual shape does not match the state",
                ));
            }
            Ok(residual)
        };

        let mut x = x0.to_owned();
        let mut residual = evaluate(x.as_ref(), &mut self.stats)?;
        let mut residual_norm = residual.norm_l2();
        if !residual_norm.is_finite() {
            return Err(newton_error(
                NONFINITE_VALUE,
                "Newton initial residual norm is not finite",
            ));
        }
        let target = options
            .residual_atol
            .max(options.residual_rtol * residual_norm);
        log::debug!("Newton initial residual: {residual_norm:.6e}, target: {target:.6e}");
        if residual_norm <= target {
            return Ok(x);
        }

        let mut a = Mat::zeros(x.nrows(), 1);
        for iteration in 1..=options.max_iters {
            self.stats.newton_iterations += 1;
            let stats = {
                let w_op = make_w_op(t, x.as_ref());
                self.stats.jacobian_evaluations += 1;
                let lin_sys = LinearSystem {
                    w_op: &w_op,
                    t,
                    x: x.as_ref(),
                    shift: w_op.shift(),
                    kind: LinearSolveKind::Newton { iteration },
                };
                self.solve_linear(lin_sys, residual.as_ref(), a.as_mut())
                    .map_err(|mut err| {
                        err.msg = format!("Newton iteration {iteration}: {err}");
                        err
                    })?
            };

            let mut alpha = 1.0;
            let mut backtracks = 0;
            let (trial, trial_residual, trial_norm) = loop {
                let trial = x.as_ref() - Scale(alpha) * a.as_ref();
                if trial.as_ref() == x.as_ref() {
                    return Err(newton_error(
                        STAGNATION,
                        format!(
                            "Newton iteration {iteration}: step leaves the state unchanged (residual {residual_norm:.6e})"
                        ),
                    ));
                }
                if trial.as_ref().is_all_finite() {
                    let trial_residual = evaluate(trial.as_ref(), &mut self.stats)?;
                    let trial_norm = trial_residual.norm_l2();
                    let acceptable = options.line_search.is_none_or(|search| {
                        trial_norm < residual_norm
                            && trial_norm
                                <= (1.0 - search.sufficient_decrease * alpha) * residual_norm
                    });
                    if trial_norm.is_finite() && (trial_norm <= target || acceptable) {
                        break (trial, trial_residual, trial_norm);
                    }
                }

                let Some(search) = options.line_search else {
                    return Err(newton_error(
                        NONFINITE_VALUE,
                        format!(
                            "Newton iteration {iteration}: non-finite trial state or residual norm"
                        ),
                    ));
                };
                if backtracks == search.max_backtracks {
                    return Err(newton_error(
                        LINE_SEARCH_FAILURE,
                        format!(
                            "Newton iteration {iteration}: line search exhausted after {backtracks} reductions (last step length {alpha:.6e}, current residual {residual_norm:.6e})"
                        ),
                    ));
                }
                alpha *= search.reduction_factor;
                backtracks += 1;
                self.stats.backtracks += 1;
            };

            let mut step_norm = 0.0_f64;
            faer::zip!(trial.as_ref(), x.as_ref()).for_each(|faer::unzip!(trial, previous)| {
                step_norm = step_norm.max((*trial - *previous).abs());
            });
            log::debug!(
                "Newton iteration {iteration}: residual {trial_norm:.6e}, step {step_norm:.6e}, alpha {alpha:.6e}, linear iterations {}, linear residual {:.6e}",
                stats.iterations,
                stats.residual_norm
            );
            if trial_norm <= target {
                return Ok(trial);
            }
            if step_norm <= options.step_tol * trial.norm_max().max(1.0) {
                return Err(newton_error(
                    STAGNATION,
                    format!(
                        "Newton iteration {iteration}: step too small (step {step_norm:.6e}, residual {trial_norm:.6e})"
                    ),
                ));
            }
            x = trial;
            residual = trial_residual;
            residual_norm = trial_norm;
        }

        Err(newton_error(
            ITERATION_LIMIT,
            format!(
                "Newton iteration limit ({}) reached with residual {residual_norm:.6e} (target {target:.6e})",
                options.max_iters
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::{FixedPrecond, PreconditionerProvider};
    use crate::test_common::TestQuadSys;
    use faer::matrix_free::Precond;
    use std::cell::Cell;
    use std::rc::Rc;

    fn scalar_jac(value: f64) -> ShiftedLinOp<'static> {
        ShiftedLinOp::new(Box::new(faer::mat![[value]]), None, Shift::JACOBIAN)
    }

    #[test]
    fn checks_initial_and_final_residuals() {
        let x0 = faer::mat![[1.0]];
        let calls = Cell::new(0);
        let residual = |_: f64, x: MatRef<'_, f64>| {
            calls.set(calls.get() + 1);
            faer::mat![[x[(0, 0)] - 1.0]]
        };
        let mut options = NewtonOptions {
            max_iters: 0,
            line_search: Some(BacktrackingOptions::default()),
            ..NewtonOptions::default()
        };
        let solution = NewtonSolver::new(options)
            .solve(0.0, x0.as_ref(), residual, |_, _| unreachable!())
            .unwrap();
        assert_eq!(solution[(0, 0)], 1.0);
        assert_eq!(calls.replace(0), 1);

        let x0 = faer::mat![[1.01]];
        options.max_iters = 1;
        let solution = NewtonSolver::new(options)
            .solve(0.0, x0.as_ref(), residual, |_, _| scalar_jac(1.0))
            .unwrap();
        assert_eq!(solution[(0, 0)], 1.0);
        assert_eq!(calls.get(), 2, "the first full step should be accepted");
    }

    #[test]
    fn backtracking_converges_from_poor_initial_guess() {
        let x0 = faer::mat![[0.1]];
        let sys = TestQuadSys::new(x0.clone());
        let mut options = NewtonOptions {
            max_iters: 6,
            ..NewtonOptions::default()
        };
        let err = NewtonSolver::new(options)
            .solve_sys(&sys, 0.0, x0.as_ref(), Shift::JACOBIAN)
            .unwrap_err();
        assert_eq!(err.error_code, ITERATION_LIMIT);

        options.line_search = Some(BacktrackingOptions::default());
        let solution = NewtonSolver::new(options)
            .solve_sys(&sys, 0.0, x0.as_ref(), Shift::JACOBIAN)
            .unwrap();
        assert!((solution[(0, 0)] - 1.0).abs() < options.residual_atol);
    }

    #[test]
    fn rejects_nonfinite_trials_and_reuses_accepted_residual() {
        let x0 = faer::mat![[9.0]];
        let invalid_trials = Cell::new(0);
        let residual_calls = Cell::new(0);
        let linearizations = Cell::new(0);
        let preconditioners = Rc::new(Cell::new(0));
        let residual = |_: f64, x: MatRef<'_, f64>| {
            let value = x[(0, 0)].sqrt() - 1.0;
            if !value.is_finite() {
                invalid_trials.set(invalid_trials.get() + 1);
            }
            residual_calls.set(residual_calls.get() + 1);
            faer::mat![[value]]
        };
        let jac = |_: f64, x: MatRef<'_, f64>| {
            linearizations.set(linearizations.get() + 1);
            scalar_jac(0.5 / x[(0, 0)].sqrt())
        };
        struct SqrtPrecond {
            calls: Rc<Cell<usize>>,
            inverse: Mat<f64>,
        }
        impl PreconditionerProvider for SqrtPrecond {
            fn prepare(
                &mut self,
                lin_sys: LinearSystem<'_>,
            ) -> Result<Option<&dyn Precond<f64>>, StepError> {
                self.calls.set(self.calls.get() + 1);
                assert_eq!(
                    lin_sys.kind,
                    LinearSolveKind::Newton {
                        iteration: self.calls.get()
                    }
                );
                self.inverse[(0, 0)] = 2.0 * lin_sys.x[(0, 0)].sqrt();
                Ok(Some(&self.inverse))
            }
        }
        let preconditioner = SqrtPrecond {
            calls: preconditioners.clone(),
            inverse: Mat::zeros(1, 1),
        };
        let options = NewtonOptions {
            line_search: Some(BacktrackingOptions::default()),
            ..NewtonOptions::default()
        };
        let mut solver = NewtonSolver::new(options)
            .with_lin_solver(GmresSolver::default().with_precond(preconditioner));
        let solution = solver.solve(0.0, x0.as_ref(), residual, jac).unwrap();
        let stats = solver.solver_stats();
        assert_eq!(stats.nonlinear_solves, 1);
        assert_eq!(stats.backtracks, invalid_trials.get());
        assert_eq!(stats.residual_evaluations, residual_calls.get());
        assert_eq!(stats.jacobian_evaluations, linearizations.get());
        assert_eq!(stats.preconditioner_requests, preconditioners.get());
        assert!((solution[(0, 0)].sqrt() - 1.0).abs() <= options.residual_atol);
        assert_eq!(invalid_trials.get(), 1);
        assert_eq!(preconditioners.get(), linearizations.get());
        assert_eq!(
            residual_calls.get(),
            1 + invalid_trials.get() + linearizations.get()
        );
    }

    #[test]
    fn shifted_direction_can_exhaust_line_search() {
        let x0 = faer::mat![[2.0]];
        let sys = TestQuadSys::new(x0.clone());
        let options = NewtonOptions {
            line_search: Some(BacktrackingOptions {
                max_backtracks: 2,
                ..BacktrackingOptions::default()
            }),
            ..NewtonOptions::default()
        };
        let err = NewtonSolver::new(options)
            .solve_sys(
                &sys,
                0.0,
                x0.as_ref(),
                Shift {
                    mass: -8.0,
                    jacobian: 1.0,
                },
            )
            .unwrap_err();
        assert_eq!(err.error_code, LINE_SEARCH_FAILURE);
        assert!(err.to_string().contains("after 2 reductions"));
    }

    #[test]
    fn reports_singular_linear_solve_and_small_step() {
        let x0 = faer::mat![[0.0]];
        let options = NewtonOptions::default();
        let residual = |_: f64, _: MatRef<'_, f64>| faer::mat![[1.0]];
        let err = NewtonSolver::new(options)
            .solve(0.0, x0.as_ref(), residual, |_, _| scalar_jac(0.0))
            .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);
        assert!(err.to_string().contains("GMRES"));

        let err = NewtonSolver::new(options)
            .solve(0.0, x0.as_ref(), residual, |_, _| scalar_jac(1e20))
            .unwrap_err();
        assert_eq!(err.error_code, STAGNATION);
    }

    #[test]
    fn uses_relative_residual_tolerance() {
        let x0 = faer::mat![[100.0]];
        let options = NewtonOptions {
            residual_atol: 0.0,
            residual_rtol: 0.6,
            max_iters: 1,
            ..NewtonOptions::default()
        };
        let solution = NewtonSolver::new(options)
            .solve(
                0.0,
                x0.as_ref(),
                |_, x| x.to_owned(),
                |_, _| scalar_jac(2.0),
            )
            .unwrap();
        assert_eq!(solution[(0, 0)], 50.0);
    }

    #[test]
    fn diagonal_preconditioning_solves_with_smaller_gmres_budget() {
        let x0 = faer::mat![[0.0], [0.0]];
        let residual =
            |_: f64, x: MatRef<'_, f64>| faer::mat![[x[(0, 0)] - 1.0], [1024.0 * x[(1, 0)] - 1.0]];
        let jac = |_: f64, _: MatRef<'_, f64>| {
            ShiftedLinOp::new(
                Box::new(faer::col![1.0, 1024.0].into_diagonal()),
                None,
                Shift::JACOBIAN,
            )
        };
        let preconditioner = FixedPrecond(faer::col![1.0, 1.0 / 1024.0].into_diagonal());
        let options = NewtonOptions {
            max_iters: 1,
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            ..NewtonOptions::default()
        };
        let err = NewtonSolver::new(options)
            .solve(0.0, x0.as_ref(), residual, jac)
            .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);

        let preconditioned = NewtonSolver::new(options)
            .with_lin_solver(GmresSolver::default().with_precond(preconditioner))
            .solve(0.0, x0.as_ref(), residual, jac)
            .unwrap();
        let full_budget = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 2,
                ..Default::default()
            },
            ..options
        };
        let unpreconditioned = NewtonSolver::new(full_budget)
            .solve(0.0, x0.as_ref(), residual, jac)
            .unwrap();
        assert!((preconditioned.as_ref() - unpreconditioned.as_ref()).norm_l2() < 1e-12);
    }

    #[test]
    fn returns_preconditioner_setup_errors_and_rejects_wrong_shape() {
        let x0 = faer::mat![[0.0]];
        let residual = |_: f64, _: MatRef<'_, f64>| faer::mat![[1.0]];
        let jac = |_: f64, _: MatRef<'_, f64>| scalar_jac(1.0);
        let options = NewtonOptions::default();
        struct FailedSetup;
        impl PreconditionerProvider for FailedSetup {
            fn prepare(
                &mut self,
                _: LinearSystem<'_>,
            ) -> Result<Option<&dyn Precond<f64>>, StepError> {
                Err(StepError {
                    error_code: 42,
                    msg: "preconditioner setup failed".into(),
                })
            }
        }
        let err = NewtonSolver::new(options)
            .with_lin_solver(GmresSolver::default().with_precond(FailedSetup))
            .solve(0.0, x0.as_ref(), residual, jac)
            .unwrap_err();
        assert_eq!(err.error_code, 42);
        assert!(err.msg.contains("preconditioner setup failed"));

        let wrong_shape = FixedPrecond(faer::matrix_free::IdentityPrecond { dim: 2 });
        let err = NewtonSolver::new(options)
            .with_lin_solver(GmresSolver::default().with_precond(wrong_shape))
            .solve(0.0, x0.as_ref(), residual, jac)
            .unwrap_err();
        assert_eq!(err.error_code, INVALID_INPUT);
        assert!(
            err.msg
                .contains("preconditioner has shape 2x2; expected 1x1")
        );
    }

    #[test]
    fn right_preconditioning_tracks_true_residual() {
        let identity = faer::matrix_free::IdentityPrecond { dim: 2 };
        let rhs = faer::mat![[1.0], [1.0]];

        // Singular preconditioner hits Arnoldi breakdown instead of falsely converging.
        let singular = faer::col![1.0, 0.0].into_diagonal();
        let options = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 5,
                ..Default::default()
            },
            ..NewtonOptions::default()
        };
        let mut solution = Mat::zeros(2, 1);
        let err = NewtonSolver::new(options)
            .with_lin_solver(GmresSolver::default().with_precond(FixedPrecond(singular.clone())))
            .solve_linear(
                LinearSystem {
                    w_op: &identity,
                    t: 0.0,
                    x: rhs.as_ref(),
                    shift: Shift::JACOBIAN,
                    kind: LinearSolveKind::Newton { iteration: 1 },
                },
                rhs.as_ref(),
                solution.as_mut(),
            )
            .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);
        assert!(err.msg.contains("broke down"));

        // Badly scaled preconditioner (M_R^{-1} = diag(1, 1e-9) on A = diag(1, 1e6)):
        // under left preconditioning this would falsely converge in 1 iteration because
        // ||M_L^{-1} r|| ~ 1e-9 < rtol * ||M_L^{-1} b||. With right preconditioning,
        // GMRES tracks the true residual ||b - A x||, rejects 1 iteration, and
        // converges to the exact solution in 2 iterations.
        let scaled_op = faer::col![1.0, 1e6].into_diagonal();
        let badly_scaled = faer::col![1.0, 1e-9].into_diagonal();
        let expected = faer::mat![[1.0], [1e-6]];
        let one_iter = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            ..NewtonOptions::default()
        };
        let mut solution = Mat::zeros(2, 1);
        let err = NewtonSolver::new(one_iter)
            .with_lin_solver(
                GmresSolver::default().with_precond(FixedPrecond(badly_scaled.clone())),
            )
            .solve_linear(
                LinearSystem {
                    w_op: &scaled_op,
                    t: 0.0,
                    x: rhs.as_ref(),
                    shift: Shift::JACOBIAN,
                    kind: LinearSolveKind::Newton { iteration: 1 },
                },
                rhs.as_ref(),
                solution.as_mut(),
            )
            .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);
        assert!(err.msg.contains("GMRES"));

        let two_iters = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 2,
                ..Default::default()
            },
            ..NewtonOptions::default()
        };
        let mut solution = Mat::zeros(2, 1);
        let stats = NewtonSolver::new(two_iters)
            .with_lin_solver(
                GmresSolver::default().with_precond(FixedPrecond(badly_scaled.clone())),
            )
            .solve_linear(
                LinearSystem {
                    w_op: &scaled_op,
                    t: 0.0,
                    x: rhs.as_ref(),
                    shift: Shift::JACOBIAN,
                    kind: LinearSolveKind::Newton { iteration: 1 },
                },
                rhs.as_ref(),
                solution.as_mut(),
            )
            .unwrap();
        assert_eq!(stats.iterations, 2);
        assert_eq!(stats.operator_products, 3);
        assert!(stats.residual_norm <= two_iters.linear.rtol * rhs.norm_l2());
        assert!((solution.as_ref() - expected.as_ref()).norm_l2() < 1e-12);
    }

    struct AffineSys;

    impl OdeSys for AffineSys {
        fn frhs(&self, _t: f64, x: MatRef<'_, f64>) -> Mat<f64> {
            faer::mat![[2.0 * x[(0, 0)] - 1.0]]
        }
    }

    #[test]
    fn finite_difference_newton_from_zero_state() {
        let x0 = faer::mat![[0.0]];
        let options = NewtonOptions {
            max_iters: 1,
            ..NewtonOptions::default()
        };
        let solution = NewtonSolver::new(options)
            .solve_sys(&AffineSys, 0.0, x0.as_ref(), Shift::JACOBIAN)
            .unwrap();
        assert_eq!(solution[(0, 0)], 0.5);
    }
}
