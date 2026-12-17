// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

use super::{
    LinOpRef, LinearSolveStats, LinearSolver, LinearSolverOptions, LinearSystemWop,
    PreconditionerProvider, prepare_precond,
};
use crate::ode_sys::StepError;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::IdentityPrecond;
use faer::matrix_free::bicgstab::{BicgParams, bicgstab, bicgstab_scratch};
use faer::prelude::*;
use faer_traits::ComplexField;

/// Faer's matrix-free BiCGSTAB with optional right preconditioning.
/// Unlike unrestarted GMRES, its workspace does not grow with the iteration limit.
///
/// ```
/// use ormatex::integrator_builder::{ImplicitIntegratorBuilder, ImplicitMethod};
/// use ormatex::linear_solver::{BicgstabSolver, FixedPrecond};
///
/// let y0 = faer::mat![[1.0], [1.0]];
/// let pc = FixedPrecond(faer::col![0.8, 0.5].into_diagonal());
/// let solver = ImplicitIntegratorBuilder::new(0.0, y0.as_ref(), ImplicitMethod::Bdf2)
///     .with_lin_solver(BicgstabSolver::default())
///     .with_precond(pc)
///     .build().unwrap();
/// ```
#[derive(Default)]
pub struct BicgstabSolver<'a, T: ComplexField = f64> {
    precond: Option<Box<dyn PreconditionerProvider<T> + 'a>>,
    workspace: Option<MemBuffer>,
}

impl<'a, T: ComplexField> BicgstabSolver<'a, T> {
    /// Construct BiCGSTAB with an optional boxed right-preconditioner provider.
    pub fn new(precond: Option<Box<dyn PreconditionerProvider<T> + 'a>>) -> Self {
        Self {
            precond,
            workspace: None,
        }
    }

    /// Install a provider owned by this BiCGSTAB instance.
    pub fn with_precond(mut self, provider: impl PreconditionerProvider<T> + 'a) -> Self {
        self.precond = Some(Box::new(provider));
        self
    }
}

impl<'a, T: ComplexField<Real = f64> + Copy> LinearSolver<'a, T> for BicgstabSolver<'a, T> {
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
        let identity = IdentityPrecond { dim: rhs.nrows() };
        let right = LinOpRef(precond.unwrap_or(&identity));
        let wop = LinOpRef(wop_sys.wop);
        let par = faer::get_global_parallelism();
        let req = bicgstab_scratch(identity, &right, &wop, rhs.ncols(), par);
        let workspace = self.workspace.get_or_insert_with(|| MemBuffer::new(req));
        if !MemStack::new(workspace).can_hold(req) {
            *workspace = MemBuffer::new(req);
        }
        let params = BicgParams {
            abs_tolerance: options.atol,
            rel_tolerance: options.rtol,
            max_iters: options.max_iters,
            // Use the supplied guess so faer initializes r = b - W*x.
            ..Default::default()
        };
        // Faer calls back only after the second product of a full iteration.
        // Convergence after the first product still increments iter_count.
        let mut full_iterations = 0;
        let info = bicgstab(
            solution,
            identity,
            right,
            wop,
            rhs,
            params,
            |_| full_iterations += 1,
            par,
            MemStack::new(workspace),
        )
        .map_err(|_| StepError {
            error_code: 2,
            msg: format!(
                "BiCGSTAB did not converge in {} iterations",
                options.max_iters
            ),
        })?;
        // A zero RHS short-circuits before computing the initial residual.
        let initial = usize::from(info.iter_count != 0 || rhs.norm_l2() != 0.0);
        Ok(LinearSolveStats {
            residual_norm: info.abs_residual,
            iterations: info.iter_count,
            operator_products: initial + info.iter_count + full_iterations,
        })
    }

    fn reset(&mut self) {
        if let Some(provider) = &mut self.precond {
            provider.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear_solver::{LinearSolveKind, WopCoeffs};

    #[test]
    fn nonsymmetric_solve_honors_budget_and_reports_unpreconditioned_residual() {
        let a = faer::mat![[4.0, -1.0, 0.0], [2.0, 5.0, 1.0], [0.0, -2.0, 3.0]];
        let expected = faer::mat![[1.0], [-2.0], [1.0]];
        let rhs = &a * &expected;
        let x = Mat::zeros(3, 1);
        let wop_sys = LinearSystemWop {
            wop: &a,
            t: 0.0,
            x: x.as_ref(),
            wop_coeffs: WopCoeffs::JACOBIAN,
            kind: LinearSolveKind::Newton { iteration: 1 },
        };
        let mut solver = BicgstabSolver::<f64>::default();
        let mut options = LinearSolverOptions {
            max_iters: 1,
            rtol: 1e-12,
            atol: 0.0,
        };
        let mut solution = Mat::zeros(3, 1);
        let err = solver
            .solve(wop_sys, rhs.as_ref(), solution.as_mut(), &options)
            .unwrap_err();
        assert_eq!(err.error_code, 2);
        assert!(err.msg.contains("BiCGSTAB"));

        options.max_iters = 10;
        solution.fill(0.0);
        let stats = solver
            .solve(wop_sys, rhs.as_ref(), solution.as_mut(), &options)
            .unwrap();
        let residual = (&rhs - &a * &solution).norm_l2();
        assert!(residual <= options.target(rhs.norm_l2()));
        assert!((residual - stats.residual_norm).abs() < 1e-13);
        assert!((2..=options.max_iters).contains(&stats.iterations));

        // A nonzero initial guess within the absolute tolerance needs no updates.
        solution[(0, 0)] += 1e-9;
        options.rtol = 0.0;
        options.atol = 1e-8;
        let stats = solver
            .solve(wop_sys, rhs.as_ref(), solution.as_mut(), &options)
            .unwrap();
        assert_eq!(stats.iterations, 0);
        assert_eq!(stats.operator_products, 1);
        assert!(stats.residual_norm > 0.0 && stats.residual_norm < options.atol);
        let zero = solver
            .solve(wop_sys, x.as_ref(), solution.as_mut(), &options)
            .unwrap();
        assert_eq!(zero.operator_products, 0);
    }
}
