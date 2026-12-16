//! Bateman decay chain with EPI2 and a finite-difference Jacobian.
//! Run with `cargo run --release --example ex_sys_2` (add `--features plot` for SVG).
use ormatex::integrator_builder::{
    DenseExpmMethod, ExponentialIntegratorBuilder, ExponentialMethod, KrylovOptions,
};
use ormatex::test_common::TestBatemanFdSys;
use ormatex::logger::print_perflog;

// optional deps for plotting
#[cfg(feature = "plot")]
use kuva::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sys = TestBatemanFdSys::new();
    let y0 = faer::mat![[0.001], [0.1], [1.0]];
    let dt = 5.0;
    let nsteps = 100;
    // EPI2 augments the three-species Jacobian with two phi-function columns.
    let dim = y0.nrows() + 2;
    let krylov = KrylovOptions::default()
        .with_dense_method(DenseExpmMethod::Pade)
        .with_m(dim)
        .with_max_dim(dim)
        .with_iom(dim)
        .with_tol(1e-15);
    let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
        .with_tol_fdt(-1.0) // autonomous system
        .with_krylov(krylov)
        .build()?;

    let mut samples = Vec::with_capacity(nsteps);
    for _ in 0..nsteps {
        let step = solver.step(&sys, dt)?;
        samples.push((step.t, step.y[(0, 0)], step.y[(1, 0)], step.y[(2, 0)]));
        solver.accept_step(step);
    }

    println!("t, x0, x1, x2");
    for &(t, c0, c1, c2) in &samples {
        println!("{t}, {c0:e}, {c1:e}, {c2:e}");
    }
    print_perflog();

    #[cfg(feature = "plot")]
    plot_time_series(&samples)?;

    Ok(())
}

#[cfg(feature = "plot")]
fn plot_time_series(samples: &[(f64, f64, f64, f64)]) -> std::io::Result<()> {
    // create plots
    let plots = vec![
        Plot::Line(
            LinePlot::new()
                .with_data(samples.iter().map(|&(t, c0, _, _)| (t, c0)))
                .with_color("steelblue")
                .with_legend("c0"),
        ),
        Plot::Line(
            LinePlot::new()
                .with_data(samples.iter().map(|&(t, _, c1, _)| (t, c1)))
                .with_color("crimson")
                .with_legend("c1"),
        ),
        Plot::Line(
            LinePlot::new()
                .with_data(samples.iter().map(|&(t, _, _, c2)| (t, c2)))
                .with_color("seagreen")
                .with_legend("c2"),
        ),
    ];
    let layout = Layout::auto_from_plots(&plots)
        .with_log_y()
        .with_log_x()
        .with_x_axis_min(0.1)
        .with_y_axis_min(1.0e-8)
        .with_x_label("Time")
        .with_y_label("Concentration");
    let svg = render_to_svg(plots, layout);
    std::fs::write("ex_2.svg", svg)
}
