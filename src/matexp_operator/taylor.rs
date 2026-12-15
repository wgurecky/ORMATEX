use faer::prelude::*;
use faer::matrix_free::LinOp;
use faer::dyn_stack::{MemBuffer, MemStack};


/// Compute the fixed-length Taylor series prefix and its final iterate.
///
/// # Arguments
///
/// * `a` - linear operator
/// * `tau` - scale applied to the entire operator
/// * `u` - rhs extended vector
/// * `p` - number of iterations
///
/// # Returns
///
/// Sum of first terms in the taylor series
/// and iteration vector, w as a tuple `(tay_pm, w)`.
///
pub fn taylor_prefix(
    a: &dyn LinOp<f64>,
    tau: f64,
    u: MatRef<f64>,
    p: usize,
) -> (Mat<f64>, Mat<f64>) {
    let par = faer::get_global_parallelism();
    let mut tay_pm = Mat::zeros(u.nrows(), u.ncols());
    let mut tmp = Mat::zeros(u.nrows(), u.ncols());
    let mut w = u.to_owned();
    let mut coeff = 1.0;
    let mut mem = MemBuffer::new(a.apply_scratch(u.ncols(), par));
    for j in 0..p {
        tay_pm += faer::Scale(coeff) * w.as_ref();
        a.apply(tmp.as_mut(), w.as_ref(), par, MemStack::new(&mut mem));
        w = faer::Scale(tau) * tmp.as_ref();
        coeff /= (j + 1) as f64;
    }
    (tay_pm, w)
}
