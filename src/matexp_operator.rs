//! Matrix exponential and phi-function actions on vectors for sparse or matrix-free operators.
//!
//! The [Krylov](krylov), [Leja](leja), and [partial fraction decomposition](pfd)
//! methods implement [`LinOpPhikvEvaluator`](crate::matexp_traits::LinOpPhikvEvaluator).

pub mod krylov;
pub mod leja;
pub mod pfd;
pub mod taylor;
