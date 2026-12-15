use faer::prelude::*;
use faer::Par;
use ormatex::matexp_cauchy::gen_cram_expm;
use ormatex::matexp_krylov::KrylovExpm;
use ormatex::matexp_leja::{LejaEllipseAdapterArnoldiIOM, LejaEllipseAdapterStatic, LejaPhiEval, LejaPoints};
use ormatex::matexp_pade::PadeExpm;
use ormatex::matexp_taylor::TaylorBandedExpm;
use ormatex::matexp_traits::{DensePhikvEvaluator, LinOpPhikvEvaluator};
use ormatex::ode_sys::DynRefExtendedLinOp;
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

fn matrix() -> Mat<f64> {
    Mat::from_fn(12, 12, |i, j| {
        if i == j { -0.5 - i as f64 / 10.0 }
        else if i + 1 == j { 0.3 }
        else if j + 1 == i { -0.2 }
        else { 0.0 }
    })
}

fn leja(reuse: bool, substeps: usize) -> LejaPhiEval {
    let adapter = LejaEllipseAdapterArnoldiIOM::new(-2.0, 0.0, 1.0, 1e-8, 8, 8, 1.1);
    let mut eval = LejaPhiEval::new(
        LejaPoints::new_from_lib("leja_circle").slice(0, 180),
        160, 1e-13, "clapm", "dd_taylor", reuse, Box::new(adapter),
    );
    eval.set_max_substeps(substeps);
    eval
}

#[test]
fn trait_objects_accept_arrays_and_subslices() {
    let a = matrix();
    let v0 = Mat::<f64>::ones(12, 1);
    let v1 = Mat::from_fn(12, 1, |i, _| (i as f64 / 3.0).sin());
    let v2 = Mat::from_fn(12, 1, |i, _| (i as f64 / 4.0).cos());
    let vectors = [v0.as_ref(), v1.as_ref(), v2.as_ref()];
    let orders = [1, 2, 0];
    let vb = &vectors[1..];
    let ks = &orders[1..];
    let scale = 0.4;
    let pade = PadeExpm::new(12);
    let expected = pade.apply_phi_k(a.as_ref(), scale, v1.as_ref(), 2, Par::Seq)
        + pade.apply_phi_k(a.as_ref(), scale, v2.as_ref(), 0, Par::Seq);

    let mut dense: Box<dyn DensePhikvEvaluator> = Box::new(gen_cram_expm(16));
    dense.apply_prepare(a.as_ref(), scale, vb, ks, Par::Seq);
    let dense_slice = dense.apply_phi_k_v(a.as_ref(), scale, vb, ks, Par::Seq);
    let dense_array = dense.apply_phi_k_v(a.as_ref(), scale, &[v1.as_ref(), v2.as_ref()], &[2, 0], Par::Seq);
    assert!((dense_slice - expected.as_ref()).norm_max() < 1e-10);
    assert!((dense_array - expected.as_ref()).norm_max() < 1e-10);

    let ext = DynRefExtendedLinOp::new(scale, &a, vb, ks);
    let mut evaluators: [Box<dyn LinOpPhikvEvaluator>; 2] = [
        Box::new(KrylovExpm::new(Box::new(PadeExpm::new(12)), 12, 30, 1e-12, Some(12))),
        Box::new(leja(true, 0)),
    ];
    for eval in &mut evaluators {
        eval.apply_prepare(&ext, 1.0, vb, ks, Par::Seq);
        let actual = eval.apply_phi_k_v(&ext, 1.0, vb, ks, Par::Seq);
        assert!((actual - expected.as_ref()).norm_max() < 1e-8);
    }
}

#[test]
#[should_panic]
fn dense_slices_reject_mismatched_lengths() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    PadeExpm::new(12).apply_phi_k_v(a.as_ref(), 0.4, &[v.as_ref()], &[], Par::Seq);
}

#[test]
#[should_panic]
fn cauchy_slices_reject_empty_input() {
    let a = matrix();
    gen_cram_expm(16).apply_phi_k_v(a.as_ref(), 0.4, &[], &[], Par::Seq);
}

#[test]
fn arbitrary_orders_match_dense_reference() {
    let a = matrix();
    let vectors: Vec<_> = (0..4).map(|j| {
        Mat::from_fn(12, 1, |i, _| (((i + 1) * (j + 1)) as f64 / 7.0).sin())
    }).collect();
    let scale = 0.4;
    let pade = PadeExpm::new(12);
    for ks in [vec![2, 0], vec![3], vec![2, 2, 0], vec![0, 0, 1], vec![0], vec![0, 1, 2]] {
        let vb: Vec<_> = vectors[..ks.len()].iter().map(|v| v.as_ref()).collect();
        let ext = DynRefExtendedLinOp::new(scale, &a, &vb, &ks);
        for tau in [1.0_f64, 0.6] {
            let mut reference = Mat::<f64>::zeros(12, 1);
            for (v, &k) in vb.iter().zip(&ks) {
                reference += tau.powi(k as i32) * pade.apply_phi_k(a.as_ref(), tau * scale, *v, k, Par::Seq);
            }
            for substeps in [0, 3] {
                let mut krylov = KrylovExpm::new(Box::new(PadeExpm::new(12)), 12, 30, 1e-12, Some(12));
                krylov.set_max_substeps(substeps);
                let actual = krylov.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
                assert!((actual - reference.as_ref()).norm_max() < 1e-9, "Krylov ks={ks:?}, tau={tau}, substeps={substeps}");
                let mut banded = KrylovExpm::new(
                    Box::new(TaylorBandedExpm::new(16, 1, 1)), 12, 30, 1e-12, Some(2),
                );
                banded.set_max_substeps(substeps);
                let actual = banded.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
                assert!((actual - reference.as_ref()).norm_max() < 1e-9, "Banded Krylov ks={ks:?}, tau={tau}, substeps={substeps}");
                for reuse in [false, true] {
                    let mut eval = leja(reuse, substeps);
                    eval.apply_prepare(&ext, tau, &vb, &ks, Par::Seq);
                    let actual = eval.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
                    assert!((actual - reference.as_ref()).norm_max() < 1e-8, "Leja ks={ks:?}, tau={tau}, substeps={substeps}, reuse={reuse}");
                }
            }
        }
    }
}

#[test]
fn cauchy_handles_reordered_and_repeated_zero_orders() {
    let a = matrix();
    let v0 = Mat::from_fn(12, 1, |i, _| (i as f64 / 3.0).sin());
    let v1 = Mat::from_fn(12, 1, |i, _| (i as f64 / 4.0).cos());
    let vb = vec![v0.as_ref(), v1.as_ref(), v0.as_ref()];
    let ks = vec![2, 0, 0];
    let pade = PadeExpm::new(12);
    let expected = pade.apply_phi_k_v(a.as_ref(), 0.4, &vb, &ks, Par::Seq);
    let mut cram = gen_cram_expm(16);
    let uncached = cram.apply_phi_k_v(a.as_ref(), 0.4, &vb, &ks, Par::Seq);
    cram.apply_prepare(a.as_ref(), 0.4, &vb, &ks, Par::Seq);
    let cached = cram.apply_phi_k_v(a.as_ref(), 0.4, &vb, &ks, Par::Seq);
    assert!((uncached - expected.as_ref()).norm_max() < 1e-10);
    assert!((cached - expected).norm_max() < 1e-10);
}

#[test]
fn leja_refreshes_scale_and_substep_prefix() {
    use faer::dyn_stack::{MemStack, StackReq};
    use faer::matrix_free::LinOp;
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug)]
    struct Counted<'a>(&'a Mat<f64>, AtomicUsize);

    impl LinOp<f64> for Counted<'_> {
        fn nrows(&self) -> usize { self.0.nrows() }
        fn ncols(&self) -> usize { self.0.ncols() }
        fn apply_scratch(&self, cols: usize, par: Par) -> StackReq {
            self.0.apply_scratch(cols, par)
        }
        fn apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.apply(out, rhs, par, stack);
        }
        fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
            self.apply(out, rhs, par, stack);
        }
    }

    let a = matrix();
    let v0 = Mat::from_fn(12, 1, |i, _| (i as f64 / 3.0).sin());
    let v3 = Mat::from_fn(12, 1, |i, _| (i as f64 / 4.0).cos());
    let vb = [v0.as_ref(), v3.as_ref()];
    let ks = [0, 3];
    let dt = 0.7;
    let pade = PadeExpm::new(12);
    for reuse in [false, true] {
        let counted = Counted(&a, AtomicUsize::new(0));
        let ext = DynRefExtendedLinOp::new(dt, &counted, &vb, &ks);
        let mut eval = leja(reuse, 0);
        eval.apply_prepare(&ext, 0.8, &vb, &ks, Par::Seq);
        assert_eq!(eval.operator_products(), counted.1.load(Ordering::Relaxed));
        for (tau, substeps) in [(0.8_f64, 0), (0.8, 3), (0.8, 0), (0.35, 2), (0.0, 2), (0.6, 2), (-0.4, 2)] {
            eval.set_max_substeps(substeps);
            let actual = eval.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
            assert_eq!(eval.operator_products(), counted.1.load(Ordering::Relaxed));
            let expected = if tau == 0.0 {
                v0.clone()
            } else {
                pade.apply_phi_k(a.as_ref(), tau * dt, v0.as_ref(), 0, Par::Seq)
                    + tau.powi(3) * pade.apply_phi_k(a.as_ref(), tau * dt, v3.as_ref(), 3, Par::Seq)
            };
            assert!((actual - expected).norm_max() < 1e-8, "tau={tau}, substeps={substeps}, reuse={reuse}");
        }
    }
}

#[test]
fn leja_dd_phi_reuses_fractional_substep_prefix() {
    let a = matrix();
    let v = Mat::from_fn(12, 1, |i, _| (i as f64 / 3.0).sin());
    let vb = [v.as_ref()];
    let ks = [3];
    let dt = 0.8;
    let ext = DynRefExtendedLinOp::new(dt, &a, &vb, &ks);
    let adapter = LejaEllipseAdapterArnoldiIOM::new(-2.0, 0.0, 1.0, 1e-8, 8, 8, 1.1);
    let mut eval = LejaPhiEval::new(
        LejaPoints::new_from_lib("leja_circle").slice(0, 100), 80, 1e-13, "clapm", "dd_phi",
        true, Box::new(adapter),
    );
    eval.set_max_substeps(3);
    for tau in [0.6_f64, -0.6] {
        eval.apply_prepare(&ext, tau, &vb, &ks, Par::Seq);
        let actual = eval.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
        let expected = tau.powi(3) * PadeExpm::new(12).apply_phi_k(a.as_ref(), tau * dt, v.as_ref(), 3, Par::Seq);
        assert!((actual - expected).norm_max() < 1e-8, "tau={tau}");
    }
}

#[test]
fn leja_prepares_spectrum_for_dt_independent_of_tau() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let vb = [v.as_ref()];
    let ks = [0];
    let ext = DynRefExtendedLinOp::new(0.7, &a, &vb, &ks);
    for reuse in [false, true] {
        let mut eval = leja(reuse, 0);
        eval.apply_prepare(&ext, 0.4, &vb, &ks, Par::Seq);
        let bounds0 = eval.leja_ellipse_adapter.get_bounds();
        let h0 = eval.leja_ellipse_adapter.get_krylov_subspace().1.unwrap();
        eval.apply_prepare(&ext, 0.8, &vb, &ks, Par::Seq);
        let bounds1 = eval.leja_ellipse_adapter.get_bounds();
        let h1 = eval.leja_ellipse_adapter.get_krylov_subspace().1.unwrap();
        assert!((bounds1.0 - bounds0.0).abs() < 1e-12);
        assert!((bounds1.1 - bounds0.1).abs() < 1e-12);
        assert!((bounds1.2 - bounds0.2).abs() < 1e-12);
        assert!((h1 - h0).norm_max() < 1e-12, "reuse={reuse}");
    }
}

#[test]
fn leja_refreshes_spectrum_when_only_dt_changes() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let vb = [v.as_ref()];
    let ks = [0];
    let mut eval = leja(false, 0);
    let ext0 = DynRefExtendedLinOp::new(0.2, &a, &vb, &ks);
    eval.apply_prepare(&ext0, 0.7, &vb, &ks, Par::Seq);
    let (shift0, scale0) = eval.leja_ellipse_adapter.get_shift_scale();
    let ext1 = DynRefExtendedLinOp::new(0.6, &a, &vb, &ks);
    eval.apply_prepare(&ext1, 0.7, &vb, &ks, Par::Seq);
    let (shift1, scale1) = eval.leja_ellipse_adapter.get_shift_scale();
    assert!((shift1 - 3.0 * shift0).abs() < 1e-10);
    assert!((scale1 - 3.0 * scale0).abs() < 1e-10);
}

#[test]
fn leja_handles_short_polynomials_and_manual_zero_prefixes() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let vb = [v.as_ref()];
    let ks = [2];
    let tau: f64 = 0.6;
    let dt = 0.0001;
    let ext = DynRefExtendedLinOp::new(dt, &a, &vb, &ks);
    let expected = tau.powi(2) * PadeExpm::new(12).apply_phi_k(a.as_ref(), tau * dt, v.as_ref(), 2, Par::Seq);

    let mut short = leja(true, 0);
    short.set_m(5);
    short.apply_prepare(&ext, tau, &vb, &ks, Par::Seq);
    let actual = short.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
    assert!((actual - expected.as_ref()).norm_max() < 1e-8);

    for points in ["leja_real", "leja_circle"] {
        let mut eval = LejaPhiEval::new(
            LejaPoints::new_from_lib(points).slice(0, 100), 80, 1e-13, "clapm", "dd_taylor",
            false, Box::new(LejaEllipseAdapterStatic::new(-2.0, 0.0, 1.0)),
        );
        eval.update_leja(-2.0, 0.0, 1.0, 3);
        let actual = eval.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
        assert!((actual - expected.as_ref()).norm_max() < 1e-8, "points={points}");
    }

    let mut degenerate = LejaPhiEval::new(
        LejaPoints::new_from_lib("leja_circle").slice(0, 100), 80, 1e-13, "clapm", "dd_taylor",
        false, Box::new(LejaEllipseAdapterStatic::new(-1.0, -1.0, 0.0)),
    );
    degenerate.set_max_substeps(3);
    let actual = degenerate.apply_phi_k_v(&ext, tau, &vb, &ks, Par::Seq);
    assert!((actual - expected).norm_max() < 1e-8);
}

#[test]
fn leja_reprepares_for_a_different_problem() {
    let dt = 0.8;
    // unscaled matrix A
    let a = matrix();
    // scaled matrix dt*A
    let a_dt = dt * a.as_ref();

    // different right hand sides for each call
    let v0 = Mat::from_fn(12, 1, |i, _| (i as f64 / 3.0).sin());
    let v1 = Mat::from_fn(12, 1, |i, _| (i as f64 / 4.0).cos());
    let vb0 = vec![v0.as_ref()];
    let ks0 = vec![2];
    // build extened linop with the original unscaled matrix A
    let ext0 = DynRefExtendedLinOp::new(dt, &a, &vb0, &ks0);
    let vb1 = vec![v1.as_ref()];
    let ks1 = vec![3];

    // build extened linop with the pre-scaled matrix dt*A
    let ext1 = DynRefExtendedLinOp::new(1.0, &a_dt, &vb1, &ks1);

    // init a single Leja PhikvEvaluator
    let mut eval = leja(true, 3);
    eval.apply_prepare(&ext0, 1.0, &vb0, &ks0, Par::Seq);
    let expected0 = PadeExpm::new(12).apply_phi_k(a.as_ref(), dt, v0.as_ref(), 2, Par::Seq);
    let first = eval.apply_phi_k_v(&ext0, 1.0, &vb0, &ks0, Par::Seq);
    assert!((first - expected0).norm_max() < 1e-8);

    // re-prepare the evaluator for a different rhs and phi order
    eval.apply_prepare(&ext1, 1.0, &vb1, &ks1, Par::Seq);
    let expected = PadeExpm::new(12).apply_phi_k(a_dt.as_ref(), 1.0, v1.as_ref(), 3, Par::Seq);
    let other = eval.apply_phi_k_v(&ext1, 1.0, &vb1, &ks1, Par::Seq);
    let single = eval.apply_phi_k(&a_dt, 1.0, v1.as_ref(), 3, Par::Seq);
    assert!((other - expected.as_ref()).norm_max() < 1e-8);
    assert!((single - expected).norm_max() < 1e-8);
}

#[test]
fn enabling_leja_reuse_after_preparation_does_not_use_stale_data() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let vb = vec![v.as_ref()];
    let ks = vec![2];
    let ext = DynRefExtendedLinOp::new(0.4, &a, &vb, &ks);
    let mut eval = leja(false, 0);
    eval.apply_prepare(&ext, 1.0, &vb, &ks, Par::Seq);
    eval.set_krylov_reuse(true);
    let actual = eval.apply_phi_k_v(&ext, 1.0, &vb, &ks, Par::Seq);
    let expected = PadeExpm::new(12).apply_phi_k(a.as_ref(), 0.4, v.as_ref(), 2, Par::Seq);
    assert!((actual - expected).norm_max() < 1e-8);
}

#[test]
fn repeated_orders_can_cancel() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let minus_v = -v.as_ref();
    let vb = vec![v.as_ref(), minus_v.as_ref()];
    let ks = vec![2, 2];
    let ext = DynRefExtendedLinOp::new(0.4, &a, &vb, &ks);
    let mut krylov = KrylovExpm::new(Box::new(PadeExpm::new(12)), 12, 30, 1e-12, None);
    assert!(krylov.apply_phi_k_v(&ext, 1.0, &vb, &ks, Par::Seq).norm_max() < 1e-12);
    let mut eval = leja(true, 0);
    eval.apply_prepare(&ext, 1.0, &vb, &ks, Par::Seq);
    assert!(eval.apply_phi_k_v(&ext, 1.0, &vb, &ks, Par::Seq).norm_max() < 1e-12);
}

#[test]
fn leja_zero_taylor_seed_can_have_nonzero_result() {
    let a = -Mat::<f64>::identity(12, 12);
    let v = Mat::<f64>::ones(12, 1);
    let half_v = 0.5 * v.as_ref();
    let vb = vec![v.as_ref(), half_v.as_ref()];
    let ks = vec![1, 2];
    let ext = DynRefExtendedLinOp::new(0.5, &a, &vb, &ks);
    let mut eval = leja(true, 3);
    eval.apply_prepare(&ext, 1.0, &vb, &ks, Par::Seq);
    let actual = eval.apply_phi_k_v(&ext, 1.0, &vb, &ks, Par::Seq);
    assert!((actual - v).norm_max() < 1e-10);
}

#[test]
#[should_panic(expected = "orders differ from the extended operator")]
fn mismatched_orders_are_rejected() {
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let vb = vec![v.as_ref()];
    let ext = DynRefExtendedLinOp::new(0.4, &a, &vb, &[2]);
    let mut eval = KrylovExpm::new(Box::new(PadeExpm::new(12)), 12, 30, 1e-12, None);
    eval.apply_phi_k_v(&ext, 1.0, &vb, &vec![0], Par::Seq);
}

#[test]
fn krylov_keeps_configured_dense_parallelism() {
    struct RecordingPade(Arc<AtomicBool>);
    impl DensePhikvEvaluator for RecordingPade {
        fn apply_phi_k(&self, a: MatRef<f64>, dt: f64, v: MatRef<f64>, k: usize, par: Par) -> Mat<f64> {
            self.0.store(matches!(par, Par::Seq), Ordering::Relaxed);
            PadeExpm::new(12).apply_phi_k(a, dt, v, k, par)
        }
    }
    let a = matrix();
    let v = Mat::<f64>::ones(12, 1);
    let observed_seq = Arc::new(AtomicBool::new(false));
    let mut eval = KrylovExpm::new(Box::new(RecordingPade(observed_seq.clone())), 12, 30, 1e-12, None);
    eval.set_dense_par(Par::Seq);
    eval.apply_phi_k(&a, 0.4, v.as_ref(), 1, Par::rayon(2));
    assert!(observed_seq.load(Ordering::Relaxed));
}
