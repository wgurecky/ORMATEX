// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

use faer::diag::Diag;
use faer::matrix_free::{LinOp, Precond};
use faer::prelude::*;
use ormatex::integrator_builder::{
    BuiltImplicitIntegrator, BuiltIntegrator, ExponentialIntegratorBuilder, ExponentialMethod,
    ImplicitIntegratorBuilder, ImplicitMethod, KrylovOptions, TaylorOptions,
};
use ormatex::linear_solver::{
    BicgstabSolver, LinearSolveStats, LinearSolver, LinearSolverOptions, LinearSystem,
    PreconditionerProvider, Shift,
};
use ormatex::newton::NewtonOptions;
use ormatex::ode_sys::{OdeSys, StepError};
use std::cell::Cell;

// Like SEMMOA's mass-normalized RAD systems, both the model and the provider
// borrow the same problem. Only the provider owns mutable numerical factors.
struct Discretization {
    mass_inv: Vec<f64>,
    stiffness: Vec<f64>,
}

impl Discretization {
    fn jac_diag(&self, i: usize) -> f64 {
        -self.mass_inv[i] * self.stiffness[i]
    }
}

struct Model<'a>(&'a Discretization);

impl OdeSys for Model<'_> {
    fn frhs(&self, _: f64, x: MatRef<f64>) -> Mat<f64> {
        Mat::from_fn(x.nrows(), 1, |i, _| self.0.jac_diag(i) * x[(i, 0)])
    }

    fn fjac(&self, _: f64, x: MatRef<f64>) -> Box<dyn LinOp<f64> + '_> {
        Box::new(Col::from_fn(x.nrows(), |i| self.0.jac_diag(i)).into_diagonal())
    }
}

struct Jacobi<'a> {
    problem: &'a Discretization,
    builds: &'a Cell<usize>,
    cache: Option<(Shift, Diag<f64>)>,
}

impl PreconditionerProvider for Jacobi<'_> {
    fn prepare(
        &mut self,
        lin_sys: LinearSystem<'_>,
    ) -> Result<Option<&dyn Precond<f64>>, StepError> {
        let shift = lin_sys.shift;
        if self.cache.as_ref().map(|(s, _)| *s) != Some(shift) {
            self.builds.set(self.builds.get() + 1);
            let inv = Col::from_fn(self.problem.mass_inv.len(), |i| {
                (shift.mass + shift.jacobian * self.problem.jac_diag(i)).recip()
            });
            self.cache = Some((shift, inv.into_diagonal()));
        }
        Ok(self.cache.as_ref().map(|(_, inv)| inv as &dyn Precond<f64>))
    }
}

impl<'a> Model<'a> {
    fn jacobi(&self, builds: &'a Cell<usize>) -> Jacobi<'a> {
        Jacobi {
            problem: self.0,
            builds,
            cache: None,
        }
    }
}

#[test]
fn borrowed_provider_in_either_builder_order_and_runtime_replacement() {
    let problem = Discretization {
        mass_inv: vec![0.5, 0.125],
        stiffness: vec![2.0, 32.0],
    };
    let builds = Cell::new(0);
    let sys = Model(&problem);
    let make = || {
        ImplicitIntegratorBuilder::new(0.0, Mat::ones(2, 1).as_ref(), ImplicitMethod::Bdf2)
            .with_newton_options(NewtonOptions {
                linear: LinearSolverOptions {
                    max_iters: 1,
                    ..Default::default()
                },
                ..Default::default()
            })
    };
    for builder in [
        make()
            .with_lin_solver(BicgstabSolver::default())
            .with_precond(sys.jacobi(&builds)),
        make()
            .with_precond(sys.jacobi(&builds))
            .with_lin_solver(BicgstabSolver::default()),
    ] {
        builds.set(0);
        let mut solver: BuiltImplicitIntegrator<'_> = builder.build().unwrap();
        let first = solver.step(&sys, 0.25).unwrap();
        solver.accept_step(first);
        solver.set_precond(None).unwrap();
        let err = solver.step(&sys, 0.25).err().unwrap();
        assert!(err.msg.contains("BiCGSTAB"), "{err}");
        solver
            .set_precond(Some(Box::new(sys.jacobi(&builds))))
            .unwrap();
        let second = solver.step(&sys, 0.25).unwrap();
        assert!((second.y[(0, 0)] - 22.0 / 35.0).abs() < 1e-12);
        solver.accept_step(second);
        let stats = solver.solver_stats();
        assert_eq!(
            (
                stats.step_attempts,
                stats.accepted_steps,
                stats.failed_steps
            ),
            (3, 2, 1)
        );
        assert_eq!(
            (
                stats.linear_solves,
                stats.linear_failures,
                stats.preconditioner_requests
            ),
            (3, 1, 2)
        );
        assert_eq!(builds.get(), 2);
        solver.reset_solver_stats();
        assert_eq!(solver.solver_stats(), Default::default());
        assert_eq!(solver.time(), 0.5);
        let third = solver.step(&sys, 0.25).unwrap();
        assert!((third.y[(0, 0)] - 24.0 / 49.0).abs() < 1e-12);
        assert_eq!(
            builds.get(),
            2,
            "statistics reset must preserve cached factors"
        );
        assert_eq!(solver.solver_stats().preconditioner_requests, 1);
        let mut erased: BuiltIntegrator<'_> = solver;
        erased.accept_step(third);
        assert_eq!(erased.time(), 0.75);
    }
}

#[test]
fn unsupported_provider_is_an_error_and_does_not_replace_borrowed_solver() {
    struct Custom<'a>(&'a Cell<usize>);
    impl LinearSolver<'_> for Custom<'_> {
        fn solve(
            &mut self,
            _: LinearSystem<'_>,
            _: MatRef<f64>,
            _: MatMut<f64>,
            _: &LinearSolverOptions,
        ) -> Result<LinearSolveStats, StepError> {
            self.0.set(self.0.get() + 1);
            Err(StepError {
                error_code: 77,
                msg: "custom solver".into(),
            })
        }
    }
    let calls = Cell::new(0);
    let problem = Discretization {
        mass_inv: vec![1.0],
        stiffness: vec![1.0],
    };
    let sys = Model(&problem);
    let make = || {
        ImplicitIntegratorBuilder::new(0.0, Mat::ones(1, 1).as_ref(), ImplicitMethod::Sdirk22)
            .with_lin_solver(Custom(&calls))
    };
    let err = make()
        .with_precond(sys.jacobi(&calls))
        .build()
        .err()
        .unwrap();
    assert!(err.to_string().contains("does not support"));
    let mut solver = make().build().unwrap();
    assert!(
        solver
            .set_precond(Some(Box::new(sys.jacobi(&calls))))
            .is_err()
    );
    assert_eq!(solver.step(&sys, 0.1).err().unwrap().error_code, 77);
    assert_eq!(calls.get(), 1);
}

#[test]
fn taylor_products_include_preparation_and_epi3_remainder_after_reset() {
    let problem = Discretization {
        mass_inv: vec![1.0],
        stiffness: vec![1.0],
    };
    let sys = Model(&problem);
    let mut solver =
        ExponentialIntegratorBuilder::new(0.0, Mat::ones(1, 1).as_ref(), ExponentialMethod::Epi3)
            .with_tol_fdt(-1.0)
            .with_taylor(TaylorOptions::default().with_m(4))
            .build()
            .unwrap();
    // Two prefix products and three nonconstant terms of the Taylor polynomial.
    let first = solver.step(&sys, 0.1).unwrap();
    assert_eq!(solver.solver_stats().jacobian_vector_products, 5);
    solver.accept_step(first);
    solver.reset_solver_stats();
    solver.step(&sys, 0.1).unwrap();
    assert_eq!(solver.solver_stats().jacobian_vector_products, 6);
}

#[test]
fn exponential_stats_include_retries_and_preserve_epi3_history() {
    let problem = Discretization {
        mass_inv: vec![0.5, 0.125],
        stiffness: vec![2.0, 32.0],
    };
    let sys = Model(&problem);
    for (method, rhs, actions) in [
        (ExponentialMethod::Epi2, 1, 1),
        (ExponentialMethod::Exprb2, 1, 1),
        (ExponentialMethod::Epi3, 1, 1),
        (ExponentialMethod::Exprb3, 2, 2),
    ] {
        let mut solver = ExponentialIntegratorBuilder::new(0.0, Mat::ones(2, 1).as_ref(), method)
            .with_tol_fdt(-1.0)
            .with_krylov(KrylovOptions::default().with_m(6).with_max_dim(20))
            .build()
            .unwrap();
        solver.step(&sys, 0.1).unwrap(); // discarded
        let step = solver.step(&sys, 0.05).unwrap();
        solver.accept_step(step);
        let stats = solver.solver_stats();
        assert_eq!(
            (
                stats.step_attempts,
                stats.accepted_steps,
                stats.failed_steps
            ),
            (2, 1, 0)
        );
        assert_eq!(stats.rhs_evaluations, 2 * rhs);
        assert_eq!(stats.jacobian_evaluations, 2);
        assert_eq!(stats.phi_preparations, 2);
        assert_eq!(stats.phi_evaluations, 2 * actions);
        assert!(stats.jacobian_vector_products > 0);
        assert!(stats.step_time >= stats.phi_time);
        solver.reset_solver_stats();
        assert_eq!(solver.solver_stats(), Default::default());
        assert_eq!(solver.time(), 0.05);
        solver.step(&sys, 0.05).unwrap();
        let expected = if method == ExponentialMethod::Epi3 {
            2
        } else {
            rhs
        };
        assert_eq!(solver.solver_stats().rhs_evaluations, expected);
    }
}
