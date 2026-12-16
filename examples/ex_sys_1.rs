//! Lotka-Volterra with EPI3 and a finite-difference Jacobian.
//! Run with `cargo run --release --example ex_sys_1` (add `--features plot` for SVG).
//! Add `--features perflog` for a performance summary.
use ormatex::integrator_builder::{
    DenseExpmMethod, ExponentialIntegratorBuilder, ExponentialMethod, KrylovOptions,
};
use ormatex::logger::{init_logger, print_perflog};
use ormatex::perflog;
use ormatex::test_common::TestLvFdSys;

// optional deps for plotting
#[cfg(feature = "plot")]
use kuva::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _logger = init_logger();
    let sys = TestLvFdSys::new();
    let y0 = faer::mat![[5.0], [4.0]]; // prey, predators
    let dt = 0.1;
    let nsteps = 240;
    let krylov = KrylovOptions::default()
        .with_m(6)
        .with_max_dim(80)
        .with_tol(1e-12);
    let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi3)
        .with_tol_fdt(-1.0) // autonomous system
        .with_krylov(krylov)
        .build()?;

    let mut samples = Vec::with_capacity(nsteps);
    for _ in 0..nsteps {
        let step = solver.step(&sys, dt)?;
        samples.push((step.t, step.y[(0, 0)], step.y[(1, 0)]));
        solver.accept_step(step);
    }

    println!("t, pred, prey");
    for &(t, prey, pred) in &samples {
        println!("{t}, {pred}, {prey}");
    }
    print_perflog();

    #[cfg(feature = "plot")]
    plot_time_series(&samples)?;

    Ok(())
}

#[cfg(feature = "plot")]
fn plot_time_series(samples: &[(f64, f64, f64)]) -> std::io::Result<()> {
    // create plots
    let plots = vec![
        Plot::Line(
            LinePlot::new()
                .with_data(samples.iter().map(|&(t, prey, _)| (t, prey)))
                .with_color("steelblue")
                .with_legend("Prey"),
        ),
        Plot::Line(
            LinePlot::new()
                .with_data(samples.iter().map(|&(t, _, pred)| (t, pred)))
                .with_color("crimson")
                .with_legend("Predators"),
        ),
    ];
    let layout = Layout::auto_from_plots(&plots)
        .with_x_label("Time")
        .with_y_label("Population");
    let svg = render_to_svg(plots, layout);
    std::fs::write("ex_1.svg", svg)
}
