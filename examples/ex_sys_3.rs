//! Bateman decay with EPI2, operator CRAM16 and sparse LU right preconditioning.
//! Run `cargo run --release --example ex_sys_3` (add `--features plot` for SVG).
use faer::matrix_free::Precond;
use faer::prelude::*;
use faer::sparse::linalg::solvers::{Lu, SymbolicLu};
use ormatex::integrator_builder::{ExponentialIntegratorBuilder, ExponentialMethod};
use ormatex::linear_solver::{
    GmresSolver, LinearSolveKind, LinearSolverOptions, LinearSystemWop, PreconditionerProvider,
    SparseLuPrecond, WopCoeffs,
};
use ormatex::matexp_dense::pade::matexp;
use ormatex::matexp_operator::pfd::PhiEvalPfd;
use ormatex::ode_sys::StepError;
use ormatex::test_common::TestBatemanSys;

#[cfg(feature = "plot")]
#[path = "common/bateman_plot.rs"]
mod bateman_plot;

#[derive(Default)]
struct Factorizations {
    symbolic: usize,
    numeric: usize,
}

struct BatemanLuPrecond<'a> {
    jac: &'a SparseColMat<usize, f64>,
    symbolic: SymbolicLu<usize>,
    factors: Vec<Option<(WopCoeffs<c64>, SparseLuPrecond<c64>)>>,
    counts: &'a mut Factorizations,
}

impl<'a> BatemanLuPrecond<'a> {
    fn new(
        jac: &'a SparseColMat<usize, f64>,
        counts: &'a mut Factorizations,
    ) -> Result<Self, faer::sparse::FaerError> {
        // This Jacobian already contains the full diagonal, so h*J - theta*I
        // has exactly the same CSC pattern at every pole and step size.
        let symbolic = SymbolicLu::try_new(jac.symbolic())?;
        counts.symbolic += 1;
        Ok(Self {
            jac,
            symbolic,
            factors: Vec::new(),
            counts,
        })
    }
}

impl PreconditionerProvider<c64> for BatemanLuPrecond<'_> {
    fn prepare(
        &mut self,
        wop_sys: LinearSystemWop<'_, c64>,
    ) -> Result<Option<&dyn Precond<c64>>, StepError> {
        let LinearSolveKind::Pfd { pole_index } = wop_sys.kind else {
            return Ok(None);
        };
        if self.factors.len() <= pole_index {
            self.factors.resize_with(pole_index + 1, || None);
        }
        let slot = &mut self.factors[pole_index];
        let wop_coeffs = wop_sys.wop_coeffs;
        // Matching W coefficients suffice here because J is constant. A nonlinear
        // model would also check the linearization before reusing its factors.
        if slot.as_ref().map(|(coeffs, _)| *coeffs) != Some(wop_coeffs) {
            let pattern = self.jac.symbolic();
            let mut values: Vec<_> = self
                .jac
                .val()
                .iter()
                .map(|&a| wop_coeffs.jacobian * a)
                .collect();
            for j in 0..self.jac.ncols() {
                for p in pattern.col_range(j) {
                    if pattern.row_idx()[p] == j {
                        values[p] += wop_coeffs.mass;
                    }
                }
            }
            let w = SparseColMatRef::new(pattern, &values);
            let lu =
                Lu::try_new_with_symbolic(self.symbolic.clone(), w).map_err(|e| StepError {
                    error_code: 2,
                    msg: format!("sparse LU failed: {e}"),
                })?;
            self.counts.numeric += 1;
            *slot = Some((wop_coeffs, SparseLuPrecond(lu)));
        }
        Ok(slot.as_ref().map(|(_, lu)| lu as &dyn Precond<c64>))
    }

    fn reset(&mut self) {
        self.factors.clear();
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sys = TestBatemanSys::new();
    let y0 = faer::mat![[0.001], [0.1], [1.0]];
    let dt = 5.0;
    let nsteps = 100;
    let mut counts = Factorizations::default();
    let precond = BatemanLuPrecond::new(&sys.jac, &mut counts)?;
    let gmres = GmresSolver::<c64>::default().with_precond(precond);
    let mut iterations = Vec::new();
    let pfd = PhiEvalPfd::cram(16)
        .with_lin_solver(gmres)
        .with_linear_options(LinearSolverOptions {
            rtol: 1e-12,
            atol: 0.0,
            max_iters: 10,
        })
        .with_solve_observer(|pole, stats| {
            // W * (LU)^-1 is the identity, so every nonzero RHS needs one iteration.
            assert_eq!(stats.iterations, 1, "pole {pole}: {stats}");
            iterations.push(stats.iterations);
        });
    let poles = pfd.num_poles();
    let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
        .with_tol_fdt(-1.0)
        .build_with_evaluator(pfd)?;

    // Independent reference for this tiny example only.
    let propagator = matexp(sys.jac.to_dense().as_ref(), dt, faer::Par::Seq);
    let mut reference = y0;
    let mut samples = Vec::with_capacity(nsteps);
    let mut max_error = 0.0_f64;
    for _ in 0..nsteps {
        let step = solver.step(&sys, dt)?;
        reference = &propagator * &reference;
        let error = (&step.y - &reference).norm_max();
        assert!(error < 1e-10, "t={}: error {error:e}", step.t);
        max_error = max_error.max(error);
        samples.push((step.t, step.y[(0, 0)], step.y[(1, 0)], step.y[(2, 0)]));
        solver.accept_step(step);
    }
    drop(solver); // release the borrowed counters and observer
    assert_eq!(iterations.len(), nsteps * poles);
    assert_eq!(counts.symbolic, 1);
    assert_eq!(counts.numeric, poles);

    println!("Bateman decay: EPI2, CRAM16, complex GMRES with sparse LU");
    println!(
        "Jacobian: {} x {}, {} nonzeros",
        sys.jac.nrows(),
        sys.jac.ncols(),
        sys.jac.compute_nnz()
    );
    println!(
        "{nsteps} steps, {poles} poles, {} complex solves",
        iterations.len()
    );
    println!(
        "Sparse LU: {} symbolic analysis, {} numeric factorizations",
        counts.symbolic, counts.numeric
    );
    let total = iterations.iter().sum::<usize>();
    println!(
        "GMRES iterations per solve: min {}, max {}, average {:.2}, total {total}",
        iterations.iter().min().unwrap(),
        iterations.iter().max().unwrap(),
        total as f64 / iterations.len() as f64
    );
    println!("Maximum absolute error vs Padé: {max_error:e}");
    println!("Final (t, x0, x1, x2): {:?}", samples.last().unwrap());
    ormatex::logger::print_perflog();
    #[cfg(feature = "plot")]
    bateman_plot::plot_time_series(&samples, "ex_3.svg")?;
    Ok(())
}

#[test]
fn factors_follow_retried_step_size_and_reset() {
    let sys = TestBatemanSys::new();
    let y0 = faer::mat![[0.001], [0.1], [1.0]];
    let mut counts = Factorizations::default();
    let precond = BatemanLuPrecond::new(&sys.jac, &mut counts).unwrap();
    let mut solves = 0;
    let pfd = PhiEvalPfd::cram(16)
        .with_lin_solver(GmresSolver::default().with_precond(precond))
        .with_solve_observer(|_, stats| {
            assert_eq!(stats.iterations, 1);
            solves += 1;
        });
    let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
        .with_tol_fdt(-1.0)
        .build_with_evaluator(pfd)
        .unwrap();
    solver.step(&sys, 5.0).unwrap();
    solver.step(&sys, 2.5).unwrap(); // retry with different W coefficients
    solver.step(&sys, 2.5).unwrap(); // reuse
    solver.reset_ic(0.0, y0);
    solver.step(&sys, 2.5).unwrap(); // numerical factors were cleared
    drop(solver);
    assert_eq!(solves, 4 * 8);
    assert_eq!(counts.symbolic, 1);
    assert_eq!(counts.numeric, 3 * 8);
}
