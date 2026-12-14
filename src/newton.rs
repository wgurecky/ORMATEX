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
//! Jacobian-free Newton-Krylov solvers for implicit time integration.
//!
//! [`jac_newton`] solves a general nonlinear residual with a user-supplied
//! linearization. [`jac_newton_sys`] works directly on an [`OdeSys`]. The linear
//! systems are solved matrix-free with GMRES. Enable residual backtracking with
//! [`NewtonOptions::line_search`]. Progress is printed to stdout.
//!
//! # References
//!
//! * Knoll, D. A. and Keyes, D. E., "Jacobian-free Newton-Krylov methods: a survey
//!   of approaches and applications", J. Comput. Phys. 193(2) (2004) 357-397,
//!   doi:10.1016/j.jcp.2003.08.010
use crate::ode_sys::{OdeSys, ShiftedLinOp, StepError};
use faer::matrix_free::{LinOp, Precond};
use faer::prelude::*;
use faer_gmres::gmres;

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
    /// Absolute tolerance on the GMRES residual 2-norm (default: `0`). Applies
    /// to the true linear residual even with right preconditioning.
    pub linear_atol: f64,
    /// GMRES tolerance relative to the right-hand side 2-norm (default: `1e-8`).
    /// Applies to the true linear residual even with right preconditioning.
    pub linear_rtol: f64,
    /// Maximum accepted Newton updates (default: `50`). Zero checks only the initial state.
    pub max_iters: usize,
    /// Maximum GMRES iterations per Newton update; must be positive (default: `1000`).
    pub max_linear_iters: usize,
    /// Optional residual backtracking (default: `None`, which takes full steps).
    pub line_search: Option<BacktrackingOptions>,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            residual_atol: 1e-8,
            residual_rtol: 0.0,
            step_tol: f64::EPSILON,
            linear_atol: 0.0,
            linear_rtol: 1e-8,
            max_iters: 50,
            max_linear_iters: 1000,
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
        if !self.linear_atol.is_finite()
            || self.linear_atol < 0.0
            || !self.linear_rtol.is_finite()
            || self.linear_rtol < 0.0
            || (self.linear_atol == 0.0 && self.linear_rtol == 0.0)
        {
            return Err(
                "linear_atol and linear_rtol must be finite and nonnegative, and at least one must be positive",
            );
        }
        if !self.step_tol.is_finite() || self.step_tol < 0.0 {
            return Err("step_tol must be finite and nonnegative");
        }
        if self.max_linear_iters == 0 {
            return Err("max_linear_iters must be positive");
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

/// Solve a Newton or mass-matrix linear system with right-preconditioned GMRES.
pub(crate) fn solve_linear_system(
    operator: &impl LinOp<f64>,
    rhs: MatRef<'_, f64>,
    mut solution: MatMut<'_, f64>,
    preconditioner: Option<&dyn Precond<f64>>,
    options: &NewtonOptions,
) -> Result<(f64, usize), StepError> {
    let n = rhs.nrows();
    if rhs.ncols() != 1
        || solution.shape() != rhs.shape()
        || operator.nrows() != n
        || operator.ncols() != n
    {
        return Err(newton_error(
            INVALID_INPUT,
            "linear system requires a square operator and a matching column vector",
        ));
    }
    if let Some(p) = preconditioner {
        if p.nrows() != n || p.ncols() != n {
            return Err(newton_error(
                INVALID_INPUT,
                format!(
                    "preconditioner has shape {}x{}; expected {n}x{n}",
                    p.nrows(),
                    p.ncols()
                ),
            ));
        }
    }

    let (residual_norm, iterations) = gmres(
        operator,
        rhs,
        solution.as_mut(),
        options.max_linear_iters,
        options.linear_rtol,
        options.linear_atol,
        None,
        preconditioner,
        faer::get_global_parallelism(),
    )
    .map_err(|err| newton_error(LINEAR_FAILURE, err.to_string()))?;
    if !residual_norm.is_finite() || !solution.as_ref().is_all_finite() {
        return Err(newton_error(
            NONFINITE_VALUE,
            "non-finite linear solve result",
        ));
    }

    Ok((residual_norm, iterations))
}

/// Solves $G(x) = 0$ with Newton-Krylov and a user-supplied linearization.
///
/// GMRES solves $J a = G(x)$ for the Newton correction $a$. The full step is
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
/// * `t` - time passed to `gf` and `gf_jac`
/// * `x0` - initial guess, an $n \times 1$ column
/// * `gf` - residual function, `gf(t, x)` returns $G(x)$ with the same shape as `x`
/// * `gf_jac` - linearization, `gf_jac(t, x)` returns the operator $J$ at $x$
/// * `gf_precond` - optional factory for a right preconditioner that approximates
///   applying $J^{-1}$. Called at most once per Newton iteration, before GMRES.
///   The factory can return `Ok(None)` for any iterate. See [`OdeSys::fprecond`]
///   for the operator contract.
/// * `options` - tolerances, iteration limits and optional backtracking
///
/// With right preconditioning, GMRES minimizes and checks the true linear
/// residual $\Vert G(x) - Ja\Vert_2 \le \max(\mathrm{linear\_atol},
/// \mathrm{linear\_rtol}\Vert G(x)\Vert_2)$ directly. Nonlinear convergence
/// and backtracking use the original nonlinear residual.
///
/// # Errors
///
/// Returns a [`StepError`] for iteration limit (1), linear solve failure (2),
/// exhausted backtracking (3), stagnation (4), invalid input (5), or a
/// non-finite state, residual or correction (6). Preconditioner setup errors
/// are propagated to the caller.
pub fn jac_newton<'jac>(
    t: f64,
    x0: MatRef<'_, f64>,
    gf: &dyn Fn(f64, MatRef<f64>) -> Mat<f64>,
    gf_jac: &dyn Fn(f64, MatRef<f64>) -> ShiftedLinOp<'jac>,
    gf_precond: Option<
        &dyn Fn(f64, MatRef<f64>) -> Result<Option<Box<dyn Precond<f64> + 'jac>>, StepError>,
    >,
    options: &NewtonOptions,
) -> Result<Mat<f64>, StepError> {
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

    let evaluate = |x: MatRef<'_, f64>| {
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
    let mut residual = evaluate(x.as_ref())?;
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
    println!("=== Newton Solve, initial residual: {residual_norm:.6e}, target: {target:.6e}");
    if residual_norm <= target {
        return Ok(x);
    }

    let mut a = Mat::zeros(x.nrows(), 1);
    for iteration in 1..=options.max_iters {
        let (lin_err, lin_iters) = {
            let jac = gf_jac(t, x.as_ref());
            let preconditioner = match gf_precond {
                Some(make_preconditioner) => make_preconditioner(t, x.as_ref())?,
                None => None,
            };
            a.fill(0.0);
            solve_linear_system(
                &jac,
                residual.as_ref(),
                a.as_mut(),
                preconditioner.as_deref(),
                options,
            )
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
                let trial_residual = evaluate(trial.as_ref())?;
                let trial_norm = trial_residual.norm_l2();
                let acceptable = options.line_search.is_none_or(|search| {
                    trial_norm < residual_norm
                        && trial_norm <= (1.0 - search.sufficient_decrease * alpha) * residual_norm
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
        };

        let mut step_norm = 0.0_f64;
        faer::zip!(trial.as_ref(), x.as_ref()).for_each(|faer::unzip!(trial, previous)| {
            step_norm = step_norm.max((*trial - *previous).abs());
        });
        println!(
            "Newton iteration {iteration}: residual {trial_norm:.6e}, step {step_norm:.6e}, alpha {alpha:.6e}, GMRES iterations {lin_iters}, GMRES residual {lin_err:.6e}"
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

/// Newton's method applied directly to an ODE system.
///
/// Solves $W a = f(t, x)$ for the correction, where $W = \gamma M + s J$
/// comes from [`OdeSys::fjac_shifted`]. With $s = 1$ and $\gamma = 0$ this is
/// the standard Newton direction for $f(t, x) = 0$.
/// Uses [`OdeSys::fprecond`] with the same `scale` and `gamma` as $W$.
///
/// Convergence and backtracking are based on $f(t, x)$, as in [`jac_newton`].
/// A shifted or scaled $W$ can produce a direction that does not decrease this
/// residual, in which case backtracking may fail. For a different residual
/// (such as a time integration stage equation), use [`jac_newton`] with the
/// corresponding residual and linearization.
///
/// # Arguments
///
/// * `t` - time at which the rhs and Jacobian are evaluated
/// * `scale` - Jacobian scale factor $s$
/// * `gamma` - shift factor $\gamma$
/// * `x0` - initial guess
/// * `sys` - the ODE system
/// * `options` - tolerances, iteration limits and optional backtracking
///
/// # Errors
///
/// Returns the same errors as [`jac_newton`].
pub fn jac_newton_sys<'a>(
    t: f64,
    scale: f64,
    gamma: f64,
    x0: MatRef<f64>,
    sys: &'a dyn OdeSys<'a>,
    options: &NewtonOptions,
) -> Result<Mat<f64>, StepError> {
    jac_newton(
        t,
        x0,
        &|t, x| sys.frhs(t, x),
        &|t, x| sys.fjac_shifted(t, x, scale, Some(gamma)),
        Some(&|t, x| sys.fprecond(t, x, scale, Some(gamma))),
        options,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ode_sys::get_fd_jac;
    use crate::test_common::TestQuadSys;
    use std::cell::Cell;

    fn scalar_jac(value: f64) -> ShiftedLinOp<'static> {
        ShiftedLinOp::new(0.0, Box::new(faer::mat![[value]]), 1.0, None, None)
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
        let solution = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &|_, _| unreachable!(),
            Some(&|_, _| unreachable!("no preconditioner for a converged initial guess")),
            &options,
        )
        .unwrap();
        assert_eq!(solution[(0, 0)], 1.0);
        assert_eq!(calls.replace(0), 1);

        let x0 = faer::mat![[1.01]];
        options.max_iters = 1;
        let solution = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &|_, _| scalar_jac(1.0),
            None,
            &options,
        )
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
        let err = jac_newton_sys(0.0, 1.0, 0.0, x0.as_ref(), &sys, &options).unwrap_err();
        assert_eq!(err.error_code, ITERATION_LIMIT);

        options.line_search = Some(BacktrackingOptions::default());
        let solution = jac_newton_sys(0.0, 1.0, 0.0, x0.as_ref(), &sys, &options).unwrap();
        assert!((solution[(0, 0)] - 1.0).abs() < options.residual_atol);
    }

    #[test]
    fn rejects_nonfinite_trials_and_reuses_accepted_residual() {
        let x0 = faer::mat![[9.0]];
        let invalid_trials = Cell::new(0);
        let residual_calls = Cell::new(0);
        let linearizations = Cell::new(0);
        let preconditioners = Cell::new(0);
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
        let preconditioner =
            |_: f64, x: MatRef<'_, f64>| -> Result<Option<Box<dyn Precond<f64>>>, StepError> {
                preconditioners.set(preconditioners.get() + 1);
                Ok(Some(Box::new(faer::mat![[2.0 * x[(0, 0)].sqrt()]])))
            };
        let options = NewtonOptions {
            line_search: Some(BacktrackingOptions::default()),
            ..NewtonOptions::default()
        };
        let solution = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &jac,
            Some(&preconditioner),
            &options,
        )
        .unwrap();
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
        let err = jac_newton_sys(0.0, 1.0, -8.0, x0.as_ref(), &sys, &options).unwrap_err();
        assert_eq!(err.error_code, LINE_SEARCH_FAILURE);
        assert!(err.to_string().contains("after 2 reductions"));
    }

    #[test]
    fn reports_singular_linear_solve_and_small_step() {
        let x0 = faer::mat![[0.0]];
        let options = NewtonOptions::default();
        let residual = |_: f64, _: MatRef<'_, f64>| faer::mat![[1.0]];
        let err = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &|_, _| scalar_jac(0.0),
            None,
            &options,
        )
        .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);
        assert!(err.to_string().contains("GMRES"));

        let err = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &|_, _| scalar_jac(1e20),
            None,
            &options,
        )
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
        let solution = jac_newton(
            0.0,
            x0.as_ref(),
            &|_, x| x.to_owned(),
            &|_, _| scalar_jac(2.0),
            None,
            &options,
        )
        .unwrap();
        assert_eq!(solution[(0, 0)], 50.0);
    }

    #[test]
    fn diagonal_preconditioning_solves_with_smaller_gmres_budget() {
        let x0 = faer::mat![[0.0], [0.0]];
        let residual =
            |_: f64, x: MatRef<'_, f64>| faer::mat![[x[(0, 0)] - 1.0], [1024.0 * x[(1, 0)] - 1.0]];
        let jac = |t: f64, _: MatRef<'_, f64>| {
            ShiftedLinOp::new(
                t,
                Box::new(faer::col![1.0, 1024.0].into_diagonal()),
                1.0,
                None,
                None,
            )
        };
        let preconditioner =
            |_: f64, _: MatRef<'_, f64>| -> Result<Option<Box<dyn Precond<f64>>>, StepError> {
                Ok(Some(Box::new(
                    faer::col![1.0, 1.0 / 1024.0].into_diagonal(),
                )))
            };
        let options = NewtonOptions {
            max_iters: 1,
            max_linear_iters: 1,
            ..NewtonOptions::default()
        };
        let err = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &jac,
            Some(&|_, _| Ok(None)),
            &options,
        )
        .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);

        let preconditioned = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &jac,
            Some(&preconditioner),
            &options,
        )
        .unwrap();
        let full_budget = NewtonOptions {
            max_linear_iters: 2,
            ..options
        };
        let unpreconditioned =
            jac_newton(0.0, x0.as_ref(), &residual, &jac, None, &full_budget).unwrap();
        assert!((preconditioned.as_ref() - unpreconditioned.as_ref()).norm_l2() < 1e-12);
    }

    #[test]
    fn returns_preconditioner_setup_errors_and_rejects_wrong_shape() {
        let x0 = faer::mat![[0.0]];
        let residual = |_: f64, _: MatRef<'_, f64>| faer::mat![[1.0]];
        let jac = |_: f64, _: MatRef<'_, f64>| scalar_jac(1.0);
        let options = NewtonOptions::default();
        let failed_setup = |_: f64, _: MatRef<'_, f64>| {
            Err(StepError {
                error_code: 42,
                msg: "preconditioner setup failed".into(),
            })
        };
        let err = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &jac,
            Some(&failed_setup),
            &options,
        )
        .unwrap_err();
        assert_eq!(err.error_code, 42);
        assert_eq!(err.msg, "preconditioner setup failed");

        let wrong_shape =
            |_: f64, _: MatRef<'_, f64>| -> Result<Option<Box<dyn Precond<f64>>>, StepError> {
                Ok(Some(Box::new(faer::matrix_free::IdentityPrecond {
                    dim: 2,
                })))
            };
        let err = jac_newton(
            0.0,
            x0.as_ref(),
            &residual,
            &jac,
            Some(&wrong_shape),
            &options,
        )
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
            max_linear_iters: 5,
            ..NewtonOptions::default()
        };
        let mut solution = Mat::zeros(2, 1);
        let err = solve_linear_system(
            &identity,
            rhs.as_ref(),
            solution.as_mut(),
            Some(&singular),
            &options,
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
            max_linear_iters: 1,
            ..NewtonOptions::default()
        };
        let mut solution = Mat::zeros(2, 1);
        let err = solve_linear_system(
            &scaled_op,
            rhs.as_ref(),
            solution.as_mut(),
            Some(&badly_scaled),
            &one_iter,
        )
        .unwrap_err();
        assert_eq!(err.error_code, LINEAR_FAILURE);
        assert!(err.msg.contains("GMRES"));

        let two_iters = NewtonOptions {
            max_linear_iters: 2,
            ..NewtonOptions::default()
        };
        let mut solution = Mat::zeros(2, 1);
        let (res_norm, iters) = solve_linear_system(
            &scaled_op,
            rhs.as_ref(),
            solution.as_mut(),
            Some(&badly_scaled),
            &two_iters,
        )
        .unwrap();
        assert_eq!(iters, 2);
        assert!(res_norm <= two_iters.linear_rtol * rhs.norm_l2());
        assert!((solution.as_ref() - expected.as_ref()).norm_l2() < 1e-12);
    }

    struct AffineSys;

    impl<'a> OdeSys<'a> for AffineSys {
        fn frhs(&self, _t: f64, x: MatRef<'_, f64>) -> Mat<f64> {
            faer::mat![[2.0 * x[(0, 0)] - 1.0]]
        }

        fn fjac(&'a self, t: f64, x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + 'a> {
            Box::new(get_fd_jac(self, t, x))
        }
    }

    #[test]
    fn finite_difference_newton_from_zero_state() {
        let x0 = faer::mat![[0.0]];
        let options = NewtonOptions {
            max_iters: 1,
            ..NewtonOptions::default()
        };
        let solution = jac_newton_sys(0.0, 1.0, 0.0, x0.as_ref(), &AffineSys, &options).unwrap();
        assert_eq!(solution[(0, 0)], 0.5);
    }
}
