// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

use super::{
    LinOpRef, LinearSolveStats, LinearSolver, LinearSolverOptions, LinearSystem,
    PreconditionerProvider, prepare_precond,
};
use crate::ode_sys::StepError;
use faer::prelude::*;

/// GMRES with optional right preconditioning. The default is unpreconditioned.
#[derive(Default)]
pub struct GmresSolver<'a> {
    precond: Option<Box<dyn PreconditionerProvider + 'a>>,
}

impl<'a> GmresSolver<'a> {
    /// Construct GMRES with an optional boxed right-preconditioner provider.
    pub fn new(precond: Option<Box<dyn PreconditionerProvider + 'a>>) -> Self {
        Self { precond }
    }

    /// Install a provider owned by this GMRES instance.
    pub fn with_precond(mut self, provider: impl PreconditionerProvider + 'a) -> Self {
        self.precond = Some(Box::new(provider));
        self
    }
}

impl<'a> LinearSolver<'a> for GmresSolver<'a> {
    fn set_precond(
        &mut self,
        provider: Option<Box<dyn PreconditionerProvider + 'a>>,
    ) -> Result<(), StepError> {
        self.precond = provider;
        Ok(())
    }

    fn has_precond(&self) -> bool {
        self.precond.is_some()
    }

    fn solve(
        &mut self,
        lin_sys: LinearSystem<'_>,
        rhs: MatRef<'_, f64>,
        solution: MatMut<'_, f64>,
        options: &LinearSolverOptions,
    ) -> Result<LinearSolveStats, StepError> {
        let precond = prepare_precond(&mut self.precond, lin_sys, rhs, solution.as_ref(), options)?;
        let w_op = LinOpRef(lin_sys.w_op);
        let (residual_norm, iterations) = faer_gmres::gmres(
            w_op,
            rhs,
            solution,
            options.max_iters,
            options.rtol,
            options.atol,
            None,
            precond,
            faer::get_global_parallelism(),
        )
        .map_err(|err| StepError {
            error_code: 2,
            msg: err.to_string(),
        })?;
        Ok(LinearSolveStats {
            residual_norm,
            iterations,
            // Initial residual plus one W-vector product per Arnoldi iteration.
            operator_products: 1 + iterations,
        })
    }

    fn reset(&mut self) {
        if let Some(provider) = &mut self.precond {
            provider.reset();
        }
    }
}
