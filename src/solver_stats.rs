// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

//! Cumulative work and wall time since construction or the last statistics reset.
//! Proposals count even if discarded or unsuccessful. Only `accept_step` records
//! acceptance. Resetting statistics does not reset the solution or solver caches.

use std::fmt;
use std::time::Duration;

/// Work performed by a DIRK or BDF stepper or a standalone Newton solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImplicitSolverStats {
    /// Calls to `step`, including failures and retries.
    pub step_attempts: usize,
    /// Calls to `accept_step`.
    pub accepted_steps: usize,
    /// Proposals returning a step error.
    pub failed_steps: usize,
    /// Wall time spent in `step`, excluding application work between steps.
    pub step_time: Duration,
    /// Nonlinear systems attempted, including converged initial guesses.
    pub nonlinear_solves: usize,
    /// Newton corrections attempted, including unsuccessful ones.
    pub newton_iterations: usize,
    /// Calls to the nonlinear residual, including line search trials.
    pub residual_evaluations: usize,
    /// Newton operators constructed.
    pub jacobian_evaluations: usize,
    /// Line search step length reductions.
    pub backtracks: usize,
    /// Linear solves attempted, including mass solves and setup failures.
    pub linear_solves: usize,
    /// Explicit-stage mass solves (a subset of `linear_solves`).
    pub mass_solves: usize,
    /// Linear solves that failed setup, convergence or result validation.
    pub linear_failures: usize,
    /// Iterations reported by the backend. An error without statistics adds none.
    pub linear_iterations: usize,
    /// W-vector products reported by linear solves that returned statistics.
    pub operator_products: usize,
    /// Requests for preconditioner preparation, not necessarily rebuilds.
    pub preconditioner_requests: usize,
    /// Wall time in the linear backend including preconditioner setup.
    pub linear_solve_time: Duration,
}

impl ImplicitSolverStats {
    /// Print a human-readable summary to stdout.
    pub fn print(&self) {
        println!("{self}");
    }
}

impl fmt::Display for ImplicitSolverStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Implicit solver statistics")?;
        writeln!(
            f,
            "  Steps             {} attempted, {} accepted, {} failed",
            self.step_attempts, self.accepted_steps, self.failed_steps
        )?;
        writeln!(
            f,
            "  Newton            {} solves, {} iterations, {} backtracks",
            self.nonlinear_solves, self.newton_iterations, self.backtracks
        )?;
        writeln!(
            f,
            "  Evaluations       {} residuals, {} Jacobians",
            self.residual_evaluations, self.jacobian_evaluations
        )?;
        writeln!(
            f,
            "  Linear solves     {} total ({} mass), {} failed",
            self.linear_solves, self.mass_solves, self.linear_failures
        )?;
        writeln!(
            f,
            "  Linear work       {} reported iterations, {} W-vector products",
            self.linear_iterations, self.operator_products
        )?;
        writeln!(
            f,
            "  Preconditioning   {} setup requests",
            self.preconditioner_requests
        )?;
        write!(
            f,
            "  Wall time         {:.3?} stepping, {:.3?} linear solves",
            self.step_time, self.linear_solve_time
        )
    }
}

/// Work performed by EPI and EXPRB, independent of the phi-function evaluator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExponentialSolverStats {
    /// Calls to `step`, including failures and retries.
    pub step_attempts: usize,
    /// Calls to `accept_step`.
    pub accepted_steps: usize,
    /// Proposals returning a step error.
    pub failed_steps: usize,
    /// Wall time spent in `step`.
    pub step_time: Duration,
    /// Direct RHS calls by the stepper, excluding work internal to a user operator.
    pub rhs_evaluations: usize,
    /// Calls to `OdeSys::fjac`.
    pub jacobian_evaluations: usize,
    /// Products reported by the phi evaluator plus explicit remainder products.
    pub jacobian_vector_products: usize,
    /// Calls to the evaluator's preparation hook.
    pub phi_preparations: usize,
    /// Top-level phi actions. A combined action counts once.
    pub phi_evaluations: usize,
    /// Wall time in phi preparation and actions.
    pub phi_time: Duration,
}

impl ExponentialSolverStats {
    /// Print a human-readable summary to stdout.
    pub fn print(&self) {
        println!("{self}");
    }
}

impl fmt::Display for ExponentialSolverStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Exponential solver statistics")?;
        writeln!(
            f,
            "  Steps             {} attempted, {} accepted, {} failed",
            self.step_attempts, self.accepted_steps, self.failed_steps
        )?;
        writeln!(
            f,
            "  Evaluations       {} RHS, {} Jacobians, {} Jacobian-vector products",
            self.rhs_evaluations, self.jacobian_evaluations, self.jacobian_vector_products
        )?;
        writeln!(
            f,
            "  Phi functions     {} preparations, {} actions",
            self.phi_preparations, self.phi_evaluations
        )?;
        write!(
            f,
            "  Wall time         {:.3?} stepping, {:.3?} phi functions",
            self.step_time, self.phi_time
        )
    }
}
