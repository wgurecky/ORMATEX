//! Matrix exponentials and phi-functions for dense matrices.
//!
//! The [Pade](pade), [partial fraction decomposition](pfd), and [Taylor](taylor)
//! methods implement [`DensePhikvEvaluator`](crate::matexp_traits::DensePhikvEvaluator).

pub mod pade;
pub mod pfd;
pub mod taylor;
