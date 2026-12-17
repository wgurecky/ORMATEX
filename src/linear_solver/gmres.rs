// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

use super::{
    LinOpRef, LinearSolveStats, LinearSolver, LinearSolverOptions, LinearSystemWop,
    PreconditionerProvider, prepare_precond,
};
use crate::ode_sys::StepError;
use faer::prelude::*;
use faer_traits::ComplexField;

/// GMRES with optional right preconditioning. The default is unpreconditioned.
#[derive(Default)]
pub struct GmresSolver<'a, T: ComplexField = f64> {
    precond: Option<Box<dyn PreconditionerProvider<T> + 'a>>,
}

impl<'a, T: ComplexField> GmresSolver<'a, T> {
    /// Construct GMRES with an optional boxed right-preconditioner provider.
    pub fn new(precond: Option<Box<dyn PreconditionerProvider<T> + 'a>>) -> Self {
        Self { precond }
    }

    /// Install a provider owned by this GMRES instance.
    pub fn with_precond(mut self, provider: impl PreconditionerProvider<T> + 'a) -> Self {
        self.precond = Some(Box::new(provider));
        self
    }
}

impl<'a, T: ComplexField<Real = f64> + Copy> LinearSolver<'a, T> for GmresSolver<'a, T> {
    fn set_precond(
        &mut self,
        provider: Option<Box<dyn PreconditionerProvider<T> + 'a>>,
    ) -> Result<(), StepError> {
        self.precond = provider;
        Ok(())
    }

    fn has_precond(&self) -> bool {
        self.precond.is_some()
    }

    fn solve(
        &mut self,
        wop_sys: LinearSystemWop<'_, T>,
        rhs: MatRef<'_, T>,
        solution: MatMut<'_, T>,
        options: &LinearSolverOptions,
    ) -> Result<LinearSolveStats, StepError> {
        let precond = prepare_precond(&mut self.precond, wop_sys, rhs, solution.as_ref(), options)?;
        let wop = LinOpRef(wop_sys.wop);
        let (residual_norm, iterations) = faer_gmres::gmres(
            wop,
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
