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
    BicgstabSolver, LinearSolveStats, LinearSolver, LinearSolverOptions, LinearSystemWop,
    PreconditionerProvider, WopCoeffs,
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
    cache: Option<(WopCoeffs, Diag<f64>)>,
}

impl PreconditionerProvider for Jacobi<'_> {
    fn prepare(
        &mut self,
        wop_sys: LinearSystemWop<'_>,
    ) -> Result<Option<&dyn Precond<f64>>, StepError> {
        let wop_coeffs = wop_sys.wop_coeffs;
        if self.cache.as_ref().map(|(coeffs, _)| *coeffs) != Some(wop_coeffs) {
            self.builds.set(self.builds.get() + 1);
            let inv = Col::from_fn(self.problem.mass_inv.len(), |i| {
                (wop_coeffs.mass + wop_coeffs.jacobian * self.problem.jac_diag(i)).recip()
            });
            self.cache = Some((wop_coeffs, inv.into_diagonal()));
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
        assert_eq!(builds.get(), 2);
        assert_eq!(solver.time(), 0.5);
        let third = solver.step(&sys, 0.25).unwrap();
        assert!((third.y[(0, 0)] - 24.0 / 49.0).abs() < 1e-12);
        assert_eq!(builds.get(), 2, "BDF2 should reuse cached factors");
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
            _: LinearSystemWop<'_>,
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
fn epi3_with_taylor_integrates_decay_after_startup() {
    let problem = Discretization {
        mass_inv: vec![1.0],
        stiffness: vec![1.0],
    };
    let sys = Model(&problem);
    for options in [
        TaylorOptions::default(),
        // Five terms miss the target over a full step but suffice with substeps.
        TaylorOptions::default().with_m(5).with_max_substeps(4),
    ] {
        let mut solver = ExponentialIntegratorBuilder::new(
            0.0, Mat::ones(1, 1).as_ref(), ExponentialMethod::Epi3,
        )
            .with_tol_fdt(-1.0)
            .with_taylor(options)
            .build()
            .unwrap();
        let first = solver.step(&sys, 0.1).unwrap();
        solver.accept_step(first);
        let second = solver.step(&sys, 0.1).unwrap();
        assert!((second.y[(0, 0)] - (-0.2_f64).exp()).abs() < 1e-8);
    }
}

#[test]
fn exponential_retries_use_only_accepted_steps() {
    let problem = Discretization {
        mass_inv: vec![0.5, 0.125],
        stiffness: vec![2.0, 32.0],
    };
    let sys = Model(&problem);
    for method in [
        ExponentialMethod::Epi2,
        ExponentialMethod::Exprb2,
        ExponentialMethod::Epi3,
        ExponentialMethod::Exprb3,
    ] {
        let mut solver = ExponentialIntegratorBuilder::new(0.0, Mat::ones(2, 1).as_ref(), method)
            .with_tol_fdt(-1.0)
            .with_krylov(KrylovOptions::default().with_m(6).with_max_dim(20))
            .build()
            .unwrap();
        solver.step(&sys, 0.1).unwrap(); // discarded
        let step = solver.step(&sys, 0.05).unwrap();
        solver.accept_step(step);
        assert_eq!(solver.time(), 0.05);
        let second = solver.step(&sys, 0.05).unwrap();
        assert!((second.y[(0, 0)] - (-0.1_f64).exp()).abs() < 1e-10);
        assert!((second.y[(1, 0)] - (-0.4_f64).exp()).abs() < 1e-10);
    }
}
