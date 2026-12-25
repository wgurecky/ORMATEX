//! Matrix exponentials and phi-functions for dense matrices.
//!
//! The [Pade](pade), [partial fraction decomposition](pfd), and [Taylor](taylor)
//! methods implement [`DensePhikvEvaluator`](crate::matexp_traits::DensePhikvEvaluator).

pub mod pade;
pub mod pfd;
pub mod taylor;

use faer::prelude::*;
use faer_traits::ComplexField;
use faer_traits::math_utils::{from_f64, mul_real};

/// Builds a band-preserving extension for the action $\varphi_k(dt A)e_1$.
/// The last $n$ rows of the first exponential column give the action.
///
/// # Arguments
///
/// * `a` - nonempty square matrix of order $n$
/// * `dt` - scale applied only to `a`
/// * `k` - number of auxiliary rows and columns
/// * `band` - lower and upper bandwidths of `a`
fn phi_e1_extension<T: ComplexField>(a: MatRef<T>, dt: f64, k: usize, band: (usize, usize)) -> Mat<T> {
    let n = a.nrows();
    assert!(n > 0 && n == a.ncols(), "phi action requires a nonempty square matrix");
    let mut ext = Mat::<T>::zeros(n + k, n + k);
    for col in 0..k {
        ext[(col + 1, col)] = T::one_impl();
    }
    let scale = from_f64::<T::Real>(dt);
    let (bl, bu) = band;
    for col in 0..n {
        let rows = col.saturating_sub(bu)..col.saturating_add(bl).saturating_add(1).min(n);
        for row in rows {
            ext[(k + row, k + col)] = mul_real(&a[(row, col)], &scale);
        }
    }
    ext
}
