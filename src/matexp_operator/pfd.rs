use faer::dyn_stack::{MemBuffer, MemStack};
use faer::complex::{Complex, Complex64, ComplexFloat};
use faer::perm::PermRef;
use faer::prelude::*;
use faer::linalg::matmul::matmul;
use faer::{Accum, Par};
use faer_traits::ComplexField;

#[derive(Debug)]
pub struct PhiEvalPfd<T> {
    /// poles
    theta: Mat<Complex<T>>,

    /// weights
    alpha: Mat<Complex<T>>,

    /// offset
    alpha_0: Complex<T>,
}
