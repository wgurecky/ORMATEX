// Copyright(c) 2026 UT-Battelle, LLC
// SPDX-License-Identifier: Apache-2.0

use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::solvers::{ShapeCore, Solve};
use faer::matrix_free::{LinOp, Precond};
use faer::sparse::linalg::solvers::Lu;
use faer::{MatMut, MatRef, Par};
use faer_traits::ComplexField;

/// Inverse action of a sparse LU factorization, suitable for right preconditioning.
/// Wrap the result of `a.sp_lu()` or `Lu::try_new_with_symbolic` to reuse
/// the factors over multiple applications without forming the inverse.
#[derive(Debug)]
pub struct SparseLuPrecond<T>(pub Lu<usize, T>);

impl<T: ComplexField> LinOp<T> for SparseLuPrecond<T> {
    fn nrows(&self) -> usize {
        self.0.nrows()
    }

    fn ncols(&self) -> usize {
        self.0.ncols()
    }

    fn apply_scratch(&self, _: usize, _: Par) -> StackReq {
        // Faer's high-level sparse solve manages its own scratch.
        StackReq::empty()
    }

    fn apply(&self, mut out: MatMut<T>, rhs: MatRef<T>, _: Par, _: &mut MemStack) {
        out.copy_from(rhs);
        self.0.solve_in_place(out);
    }

    fn conj_apply(&self, mut out: MatMut<T>, rhs: MatRef<T>, _: Par, _: &mut MemStack) {
        out.copy_from(rhs);
        self.0.solve_conjugate_in_place(out);
    }
}

impl<T: ComplexField> Precond<T> for SparseLuPrecond<T> {}
