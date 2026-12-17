use kuva::prelude::*;

pub fn plot_time_series(samples: &[(f64, f64, f64, f64)], path: &str) -> std::io::Result<()> {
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
    std::fs::write(path, render_to_svg(plots, layout))
}
