// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

use faer::Par;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::{LinOp, Precond};
use faer::prelude::*;
use ormatex::integrator_builder::{ExponentialIntegratorBuilder, ExponentialMethod};
use ormatex::linear_solver::{
    BicgstabSolver, GmresSolver, LinearSolveKind, LinearSolveStats, LinearSolver,
    LinearSolverOptions, LinearSystemWop, PreconditionerProvider, SparseLuPrecond, WopCoeffs,
};
use ormatex::matexp_dense::pade::{matexp, phi_ext};
use ormatex::matexp_operator::pfd::{ComplexShiftedLinOp, PhiEvalPfd};
use ormatex::matexp_traits::LinOpPhikvEvaluator;
use ormatex::ode_sys::{DynRefExtendedLinOp, OdeSys, StepError};
use ormatex::test_common::{TestBatemanFdSys, TestBatemanSys, TestLvSys};

#[test]
fn shifted_operator_and_sparse_inverse_include_conjugate_action() {
    let a = faer::mat![[-3., 2.], [1., -4.]];
    let gamma = c64::new(1.0, -3.0);
    let op = ComplexShiftedLinOp::new(&a, 0.5, gamma);
    let w = Mat::from_fn(2, 2, |i, j| {
        0.5 * a[(i, j)] + if i == j { gamma } else { c64::ZERO }
    });
    let entries =
        [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(i, j)| faer::sparse::Triplet::new(i, j, w[(i, j)]));
    let sparse = SparseColMat::try_new_from_triplets(2, 2, &entries).unwrap();
    let inverse = SparseLuPrecond(sparse.sp_lu().unwrap());
    let x = faer::mat![[c64::I, c64::ONE], [gamma, -gamma]];
    for conjugate in [false, true] {
        let apply = |a: &dyn LinOp<c64>, b: &Mat<c64>| {
            let mut y = Mat::zeros(2, 2);
            let mut buf = MemBuffer::new(a.apply_scratch(2, Par::Seq));
            let stack = MemStack::new(&mut buf);
            if conjugate {
                a.conj_apply(y.as_mut(), b.as_ref(), Par::Seq, stack);
            } else {
                a.apply(y.as_mut(), b.as_ref(), Par::Seq, stack);
            }
            y
        };
        let rhs = apply(&op, &x);
        assert!((&rhs - apply(&w, &x)).norm_max() < 1e-13);
        assert!((apply(&inverse, &rhs) - &x).norm_max() < 1e-13);
    }
}

#[test]
fn sparse_products_match_dense_pade() {
    let sys = TestBatemanSys::new();
    let dt = 0.25;
    let z = dt * sys.jac.to_dense();
    let eye = Mat::identity(3, 3);
    for (mut pfd, tol) in [
        (PhiEvalPfd::cram(8), 1e-7),
        (PhiEvalPfd::cram(12), 1e-10),
        (PhiEvalPfd::cram(16), 1e-11),
        (PhiEvalPfd::parabolic(24), 1e-8),
    ] {
        let result = pfd
            .try_apply_phi_k(&sys.jac, dt, eye.as_ref(), 0, Par::Seq)
            .unwrap();
        assert!((result - matexp(z.as_ref(), 1.0, Par::Seq)).norm_max() < tol);
    }
    let v = faer::mat![[1.0], [2.0], [-0.5]];
    for k in 0..=3 {
        let expected = phi_ext(z.as_ref(), k, Par::Seq) * &v;
        let mut pfd = PhiEvalPfd::cram(16);
        let actual = pfd.apply_phi_k(&sys.jac, dt, v.as_ref(), k, Par::Seq);
        assert!((actual - &expected).norm_max() < 1e-10);
        let mut bicg = PhiEvalPfd::cram(16).with_lin_solver(BicgstabSolver::default());
        let actual = bicg
            .try_apply_phi_k(&sys.jac, dt, v.as_ref(), k, Par::Seq)
            .unwrap();
        assert!((actual - &expected).norm_max() < 1e-10);
    }
}

#[test]
fn zero_scale_and_cancelled_vectors_need_no_solves() {
    let a = TestBatemanSys::new().jac;
    let v = Mat::<f64>::ones(3, 1);
    let neg = -&v;
    let vb = [v.as_ref(), neg.as_ref()];
    let mut pfd = PhiEvalPfd::cram(16).with_solve_observer(|_, _| panic!("unexpected solve"));
    for (h, tau, ks, expected) in [
        (0.0, 0.5, [0, 2], 0.875),
        (1.0, 0.0, [0, 3], 1.0),
        (1.0, 1.0, [2, 2], 0.0),
    ] {
        let ext = DynRefExtendedLinOp::new(h, &a, &vb, &ks);
        let actual = pfd.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
        assert_eq!(actual, expected * &v);
    }
    assert_eq!(pfd.apply_phi_k(&a, 0.0, v.as_ref(), 2, Par::Seq), 0.5 * &v);
}

#[test]
fn matrix_free_jacobian_matches_analytic_decay() {
    let sys = TestBatemanFdSys::new();
    let v = faer::mat![[0.001], [0.1], [1.0]];
    let jac = sys.fjac(0.0, v.as_ref());
    let y = PhiEvalPfd::cram(16)
        .try_apply_phi_k(jac.as_ref(), 0.1, v.as_ref(), 0, Par::Seq)
        .unwrap();
    let expected = matexp(TestBatemanSys::new().jac.to_dense().as_ref(), 0.1, Par::Seq) * &v;
    assert!((y - expected).norm_max() < 1e-7);
}

#[test]
fn standalone_custom_backend_must_meet_the_residual_target() {
    struct NoProgress;
    impl LinearSolver<'_, c64> for NoProgress {
        fn solve(
            &mut self,
            wop_sys: LinearSystemWop<'_, c64>,
            rhs: MatRef<c64>,
            x: MatMut<c64>,
            _: &LinearSolverOptions,
        ) -> Result<LinearSolveStats, StepError> {
            assert!(wop_sys.linearization().is_none());
            assert_eq!(x.norm_l2(), 0.0);
            Ok(LinearSolveStats {
                iterations: 0,
                operator_products: 0,
                residual_norm: rhs.norm_l2(),
            })
        }
    }
    let a = TestBatemanSys::new().jac;
    let mut pfd = PhiEvalPfd::cram(16).with_lin_solver(NoProgress);
    let err = pfd
        .try_apply_phi_k(&a, 1.0, Mat::ones(3, 1).as_ref(), 1, Par::Seq)
        .unwrap_err();
    assert_eq!(err.error_code, 2);
    assert!(err.msg.contains("outside tolerance"));
}

#[test]
fn all_methods_integrate_decay_and_propagate_unpreconditioned_failure() {
    let sys = TestBatemanSys::new();
    let y0 = faer::mat![[0.001], [0.1], [1.0]];
    let dt = 5.0;
    let expected = matexp(sys.jac.to_dense().as_ref(), 2.0 * dt, Par::Seq) * &y0;
    for method in [
        ExponentialMethod::Epi2,
        ExponentialMethod::Epi3,
        ExponentialMethod::Exprb2,
        ExponentialMethod::Exprb3,
    ] {
        let builder =
            ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), method).with_tol_fdt(-1.0);
        let mut solver = builder.build_with_evaluator(PhiEvalPfd::cram(16)).unwrap();
        for _ in 0..2 {
            let step = solver.step(&sys, dt).unwrap();
            solver.accept_step(step);
        }
        assert!((solver.state() - &expected).norm_max() < 1e-10);
        let limited = PhiEvalPfd::cram(16).with_linear_options(LinearSolverOptions {
            max_iters: 1,
            ..Default::default()
        });
        let mut solver = builder.build_with_evaluator(limited).unwrap();
        let err = solver.step(&sys, dt).err().unwrap();
        assert_eq!(err.error_code, 2);
        assert!(err.msg.contains("PFD pole 0"));
        assert_eq!(solver.time(), 0.0);
        assert_eq!(solver.state(), y0);
    }
}

#[test]
fn exprb_correction_passes_original_linearization_and_propagates_setup_error() {
    struct Check<'a> {
        state: MatRef<'a, f64>,
        wop_coeffs_history: Vec<WopCoeffs<c64>>,
    }
    impl PreconditionerProvider<c64> for Check<'_> {
        fn prepare(
            &mut self,
            wop_sys: LinearSystemWop<'_, c64>,
        ) -> Result<Option<&dyn Precond<c64>>, StepError> {
            let (t, state) = wop_sys.linearization().unwrap();
            assert_eq!(t, 2.0);
            assert_eq!(state, self.state);
            assert_eq!(wop_sys.wop_coeffs.jacobian, c64::new(0.01, 0.0));
            let LinearSolveKind::Pfd { pole_index } = wop_sys.kind else {
                panic!()
            };
            if self.wop_coeffs_history.len() == 8 {
                assert_eq!(pole_index, 0);
                assert_eq!(wop_sys.wop_coeffs, self.wop_coeffs_history[0]);
                return Err(StepError {
                    error_code: 77,
                    msg: "correction setup".into(),
                });
            }
            assert_eq!(pole_index, self.wop_coeffs_history.len());
            self.wop_coeffs_history.push(wop_sys.wop_coeffs);
            Ok(None)
        }
    }
    let y0 = faer::mat![[5.0], [4.0]];
    let check = Check {
        state: y0.as_ref(),
        wop_coeffs_history: Vec::new(),
    };
    let pfd = PhiEvalPfd::cram(16).with_lin_solver(GmresSolver::default().with_precond(check));
    let mut solver = ExponentialIntegratorBuilder::new(2.0, y0.as_ref(), ExponentialMethod::Exprb3)
        .build_with_evaluator(pfd)
        .unwrap();
    let err = solver.step(&TestLvSys::new(), 0.01).err().unwrap();
    assert_eq!(err.error_code, 77);
    assert!(err.msg.contains("correction setup"));
    assert_eq!(solver.time(), 2.0);
}
