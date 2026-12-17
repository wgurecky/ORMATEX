/*
 * Copyright(c) 2025 UT-Battelle, LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
//! Definition of the ODE system interface and supporting linear operators.
//!
//! This module defines the [`OdeSys`] trait, which users implement to describe
//! an initial value problem
//!
//! $$ M \thinspace \frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0 $$
//!
//! (with $M = I$ unless a mass matrix is supplied) so that it can be advanced by
//! the exponential, implicit and explicit integrators in this crate. Note that
//! a non-identity mass matrix is only supported by the implicit integrators,
//! see [`OdeSys::fmass`].
//!
//! It also provides the shared building blocks used by the integrators:
//!
//! * [`StepResult`] and [`StepError`] - the result and error of a single time step.
//! * [`FdJacLinOp`] - a matrix-free finite difference Jacobian-vector product.
//! * [`ShiftedLinOp`] - the shifted and scaled operator $\gamma M + s J$ used by
//!   implicit methods.
//! * [`ExtendedLinOp`] and [`DynRefExtendedLinOp`] - augmented operators that allow
//!   a linear combination of $\varphi_k$ function products to be evaluated with a
//!   single matrix exponential action.
//! * [`get_fd_jac`] and [`apply_linop`] - helper functions.
use crate::mat_utils::forward_difference_jvp;
use faer::Par;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::mat::AsMatMut;
use faer::matrix_free::LinOp;
use faer::prelude::*;
use num_traits::{ConstOne, ConstZero};
use reborrow::ReborrowMut;
use std::{error::Error, fmt, ops::Neg};

/// Error returned when a time integrator fails to produce a step.
///
/// Its `Display` implementation prints the failure message.
#[derive(Debug)]
pub struct StepError {
    /// Integrator specific error code
    pub error_code: usize,
    /// Human readable description of the failure
    pub msg: String,
}

impl Error for StepError {}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

/// Result of a single (proposed) time step.
///
/// Returned by [`crate::ode_traits::IntegrateSys::step`]. The step is only
/// recorded by the integrator once it is passed to `accept_step`.
///
/// # Type parameters
///
/// * `T` - time type (typically `f64`)
/// * `S` - system state type (typically `faer::Mat<f64>`)
#[derive(Clone)]
pub struct StepResult<T, S> {
    /// System time at the end of the step, $t_{n+1}$
    pub t: T,
    /// Time step size taken, $\Delta t$
    pub dt: T,
    /// System state at the end of the step, $y_{n+1}$
    pub y: S,
    /// Embedded error estimate. `Some` only if the method provides an embedded
    /// error estimate, otherwise `None`.
    pub err: Option<f64>,
}
impl<T, S> StepResult<T, S> {
    /// Create a new step result.
    ///
    /// # Arguments
    ///
    /// * `t` - system time at the end of the step
    /// * `dt` - time step size taken
    /// * `y` - system state at the end of the step
    /// * `err` - embedded error estimate, if the method provides one
    pub fn new(t: T, dt: T, y: S, err: Option<f64>) -> Self {
        Self { t, dt, y, err }
    }
}

/// Builds the reversed forcing columns and the shift matrix.
fn build_extended_blocks(vb: &[MatRef<f64>], ks: &[usize]) -> (Mat<f64>, Mat<f64>) {
    assert!(!vb.is_empty(), "extended operator requires at least one vector");
    assert_eq!(vb.len(), ks.len(), "one order is required per vector");
    let n = vb[0].nrows();
    assert!(vb.iter().all(|v| v.nrows() == n && v.ncols() == 1));
    let p = *ks.iter().max().unwrap();
    let mut bmat = Mat::<f64>::zeros(n, p);
    for (v, &k) in vb.iter().zip(ks) {
        if k > 0 {
            let mut col = bmat.col_mut(p - k);
            col += v.col(0);
        }
    }
    let kmat = Mat::from_fn(p, p, |r, c| if c == r + 1 { 1.0 } else { 0.0 });
    (bmat, kmat)
}

/// Builds [sum(v for k=0); 0; ...; 1].
fn build_extended_v(vb: &[MatRef<f64>], ks: &[usize], p: usize) -> (Mat<f64>, usize) {
    assert!(!vb.is_empty(), "extended operator requires at least one vector");
    assert_eq!(vb.len(), ks.len(), "one order is required per vector");
    let n = vb[0].nrows();
    assert!(vb.iter().all(|v| v.nrows() == n && v.ncols() == 1));
    let mut out = Mat::<f64>::zeros(n + p, 1);
    for (v, &k) in vb.iter().zip(ks) {
        if k == 0 {
            let mut top = out.get_mut(0..n, ..);
            top += v.as_ref();
        }
    }
    if p > 0 {
        out[(n + p - 1, 0)] = 1.0;
    }
    (out, n)
}

/// Applies [[dt*A, B], [0, K]] without temporary product matrices.
fn extended_apply(
    inner: &dyn LinOp<f64>,
    bmat: MatRef<f64>,
    dt: f64,
    mut out: MatMut<f64>,
    rhs: MatRef<f64>,
    parallelism: Par,
    stack: &mut MemStack,
) {
    let n = bmat.nrows();
    let p = bmat.ncols();
    assert_eq!(rhs.nrows(), n + p);
    assert_eq!(out.nrows(), n + p);
    assert_eq!(out.ncols(), rhs.ncols());
    let mut top = out.rb_mut().get_mut(0..n, ..);
    inner.apply(top.rb_mut(), rhs.get(0..n, ..), parallelism, stack);
    faer::zip!(top.rb_mut()).for_each(|faer::unzip!(y)| *y = dt * *y);
    if p == 0 {
        return;
    }
    faer::linalg::matmul::matmul(top, faer::Accum::Add, bmat, rhs.get(n.., ..), 1.0, Par::Seq);
    // K has ones only on its first superdiagonal.
    out.rb_mut()
        .get_mut(n..n + p - 1, ..)
        .copy_from(rhs.get(n + 1.., ..));
    out.rb_mut().row_mut(n + p - 1).fill(0.0);
}

/// Apply a linear operator to a matrix or vector and return the result.
///
/// Convenience helper that allocates the output matrix (and uses faer's global
/// parallelism setting), so it performs an extra allocation compared to calling
/// `LinOp::apply` directly.
///
/// # Arguments
///
/// * `lop` - linear operator $A$
/// * `q` - matrix or column vector to apply the operator to
///
/// # Returns
///
/// The product $A q$ as a new matrix with `lop.nrows()` rows and `q.ncols()` columns.
pub fn apply_linop(lop: &dyn LinOp<f64>, q: MatRef<f64>) -> Mat<f64> {
    let mut out = faer::Mat::zeros(lop.nrows(), q.ncols());
    let par = faer::get_global_parallelism();
    let mut buffer = MemBuffer::new(lop.apply_scratch(q.ncols(), par));
    lop.apply(out.as_mut(), q, par, MemStack::new(&mut buffer));
    out
}

/// Augmented linear operator that owns its inner operator.
///
/// Wraps a linear operator $A$ ($n \times n$) and applies the augmented
/// $(n+p) \times (n+p)$ operator, $\tilde A =$
///
/// ```text
/// [ dt*A   B ]
/// [  0     K ]
/// ```
///
/// to a vector. Here `dt` is a scale factor for the inner operator (typically
/// the step size), $p$ is the largest order in `ks`, and $B$ contains the
/// vectors in reverse order. Vectors with the same positive order are summed;
/// missing orders have zero columns. $K$ is the shift matrix with ones on the
/// first superdiagonal. The first $n$ entries of
/// $\exp(\tau \tilde A) \tilde v$ are
/// $\sum_j \tau^{k_j} \varphi_{k_j}(\tau \Delta t A) v_j$.
///
/// Use [`ExtendedLinOp::get_v`] to build the matching starting vector.
///
/// Example use:
///
/// ```ignore
/// let elop = ExtendedLinOp::new(dt, lop, &vb, &ks);
/// let (v, n) = elop.get_v(&vb);
/// let mut res = faer::Mat::zeros(elop.nrows(), 1);
/// elop.apply(res.as_mut(), v.as_ref(), ..);
/// ```
///
/// Both `nrows` and `ncols` report the extended size $n+p$.
pub struct ExtendedLinOp<'a> {
    dt: f64,
    inner_lop: Box<dyn LinOp<f64> + 'a>,
    bmat: faer::Mat<f64>,
    kmat: faer::Mat<f64>,
    ks: Vec<usize>,
}

impl<'a> ExtendedLinOp<'a> {
    /// Build the extended operator.
    ///
    /// # Arguments
    ///
    /// * `dt` - scale factor applied to the inner operator (typically the global step size)
    /// * `inner_lop` - the inner $n \times n$ linear operator $A$
    /// * `vb` - nonempty collection of $n \times 1$ vectors
    /// * `ks` - phi-function order for each vector in `vb`
    ///
    /// # Panics
    ///
    /// Panics if the orders, vector shapes, or inner operator dimensions do not match.
    pub fn new(dt: f64, inner_lop: Box<dyn LinOp<f64> + 'a>, vb: &[MatRef<f64>], ks: &[usize]) -> Self {
        let (bmat, kmat) = build_extended_blocks(vb, ks);
        assert_eq!(inner_lop.nrows(), bmat.nrows());
        assert_eq!(inner_lop.ncols(), bmat.nrows());
        Self {
            dt,
            inner_lop,
            bmat,
            kmat,
            ks: ks.to_vec(),
        }
    }

    /// Returns the unscaled inner linear operator.
    ///
    /// # Returns
    ///
    /// A shared reference to the wrapped operator.
    pub fn inner_lop(&self) -> &dyn LinOp<f64> {
        self.inner_lop.as_ref()
    }

    /// Returns the scaled inner linear operator.
    ///
    /// # Returns
    ///
    /// The wrapped operator, $\Delta t A$.
    pub fn inner_scaled_lop(&self) -> ScaledLinOp<'_> {
        ScaledLinOp { inner_lop: self.inner_lop.as_ref(), scale: self.dt }
    }

    /// Create the starting vector for this extended linop.
    ///
    /// The first $n$ entries are the sum of vectors with order zero. The
    /// remaining $p$ entries are zero except for the last, which is one.
    ///
    /// # Arguments
    ///
    /// * `vb` - vectors used to build the operator, unchanged and in the same order
    ///
    /// # Returns
    ///
    /// A tuple `(v, n)` of the extended vector and the size $n$ of the original system.
    ///
    /// # Panics
    ///
    /// Panics if the number or shapes of the vectors do not match the operator.
    pub fn get_v(&self, vb: &[MatRef<f64>]) -> (Mat<f64>, usize) {
        let (v, n) = build_extended_v(vb, &self.ks, self.kmat.nrows());
        assert_eq!(n, self.bmat.nrows());
        (v, n)
    }
}

impl<'a> fmt::Debug for ExtendedLinOp<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dt={:?}, \n", self.dt)
    }
}

impl<'a> LinOp<f64> for ExtendedLinOp<'a> {
    fn apply_scratch(&self, rhs_ncols: usize, parallelism: Par) -> StackReq {
        let _ = parallelism;
        let _ = rhs_ncols;
        self.inner_lop.apply_scratch(rhs_ncols, parallelism)
    }

    /// Number of rows in the linop
    fn nrows(&self) -> usize {
        self.inner_lop.nrows() + self.kmat.nrows()
    }

    /// Number of cols in the linop
    fn ncols(&self) -> usize {
        self.inner_lop.ncols() + self.kmat.ncols()
    }

    /// Apply the extended lop
    fn apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, parallelism: Par, stack: &mut MemStack) {
        extended_apply(
            &*self.inner_lop,
            self.bmat.as_ref(),
            self.dt,
            out,
            rhs,
            parallelism,
            stack,
        );
    }

    fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        self.apply(out, rhs, par, stack);
    }
}

/// Augmented linear operator that borrows its inner operator.
///
/// Same construction as [`ExtendedLinOp`] (the augmented operator
/// with blocks $\Delta t A$, $B$, $0$, $K$), but the inner operator is held by
/// reference as a `&dyn LinOp<f64>`, and `nrows`/`ncols` report the extended
/// size $n+p$. This is the operator passed to the phi-function evaluators
/// in [`crate::matexp_traits::LinOpPhikvEvaluator`].
pub struct DynRefExtendedLinOp<'a> {
    /// The time step size
    pub dt: f64,
    inner_lop: &'a dyn LinOp<f64>,
    bmat: faer::Mat<f64>,
    kmat: faer::Mat<f64>,
    ks: Vec<usize>,
    linearization: Option<(f64, MatRef<'a, f64>)>,
}

impl<'a> DynRefExtendedLinOp<'a> {
    /// Build the extended operator.
    ///
    /// # Arguments
    ///
    /// * `dt` - scale factor applied to the inner operator (typically the global step size)
    /// * `inner_lop` - the inner $n \times n$ linear operator $A$, borrowed
    /// * `vb` - nonempty collection of $n \times 1$ vectors
    /// * `ks` - phi-function order for each vector in `vb`
    ///
    /// # Panics
    ///
    /// Panics if the orders, vector shapes, or inner operator dimensions do not match.
    pub fn new(dt: f64, inner_lop: &'a dyn LinOp<f64>, vb: &[MatRef<f64>], ks: &[usize]) -> Self {
        let (bmat, kmat) = build_extended_blocks(vb, ks);
        assert_eq!(inner_lop.nrows(), bmat.nrows());
        assert_eq!(inner_lop.ncols(), bmat.nrows());
        Self {
            dt,
            inner_lop,
            bmat,
            kmat,
            ks: ks.to_vec(),
            linearization: None,
        }
    }

    /// Attach the point where the inner Jacobian was evaluated, for use by
    /// state-dependent preconditioners. Standalone matrix products omit it.
    pub fn with_linearization(mut self, t: f64, x: MatRef<'a, f64>) -> Self {
        assert_eq!(x.shape(), (self.inner_lop.nrows(), 1));
        self.linearization = Some((t, x));
        self
    }

    /// The original real ODE linearization, if supplied.
    pub fn linearization(&self) -> Option<(f64, MatRef<'a, f64>)> {
        self.linearization
    }

    /// Returns the unscaled inner linear operator.
    ///
    /// # Returns
    ///
    /// A shared reference to the wrapped operator, $A$.
    pub fn inner_lop(&self) -> &dyn LinOp<f64> {
        self.inner_lop
    }

    /// Returns the scaled inner linear operator.
    ///
    /// # Returns
    ///
    /// The wrapped operator, $\Delta t A$.
    pub fn inner_scaled_lop(&self) -> ScaledLinOp<'_> {
        ScaledLinOp { inner_lop: self.inner_lop, scale: self.dt }
    }

    /// Phi orders used to construct the extended operator, in input order.
    pub fn orders(&self) -> &[usize] {
        &self.ks
    }

    pub(crate) fn assert_orders(&self, ks: &[usize]) {
        assert_eq!(self.orders(), ks, "orders differ from the extended operator");
    }

    /// Create the starting vector for this extended linop.
    ///
    /// The first $n$ entries are the sum of vectors with order zero. The
    /// remaining $p$ entries are zero except for the last, which is one.
    ///
    /// # Arguments
    ///
    /// * `vb` - vectors used to build the operator, unchanged and in the same order
    ///
    /// # Returns
    ///
    /// A tuple `(v, n)` of the extended vector and the size $n$ of the original system.
    ///
    /// # Panics
    ///
    /// Panics if the number or shapes of the vectors do not match the operator.
    pub fn get_v(&self, vb: &[MatRef<f64>]) -> (Mat<f64>, usize) {
        let (v, n) = build_extended_v(vb, &self.ks, self.kmat.nrows());
        assert_eq!(n, self.bmat.nrows());
        (v, n)
    }
}

impl<'a> fmt::Debug for DynRefExtendedLinOp<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dt={:?}, \n", self.dt)
    }
}

impl<'a> LinOp<f64> for DynRefExtendedLinOp<'a> {
    fn apply_scratch(&self, rhs_ncols: usize, parallelism: Par) -> StackReq {
        // let _ = parallelism;
        // let _ = rhs_ncols;
        // StackReq::empty()
        self.inner_lop.apply_scratch(rhs_ncols, parallelism)
    }

    /// Number of rows in the linop
    fn nrows(&self) -> usize {
        self.inner_lop.nrows() + self.kmat.nrows()
    }

    /// Number of cols in the linop
    fn ncols(&self) -> usize {
        self.inner_lop.ncols() + self.kmat.ncols()
    }

    /// Apply the extended lop
    fn apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, parallelism: Par, stack: &mut MemStack) {
        extended_apply(
            self.inner_lop,
            self.bmat.as_ref(),
            self.dt,
            out,
            rhs,
            parallelism,
            stack,
        );
    }

    fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        self.apply(out, rhs, par, stack);
    }
}

/// Signed coefficients of the W operator `W = mass * M + jacobian * J`.
///
/// The implicit steppers use `f64`. Complex coefficients can describe a
/// partial-fraction term with denominator `h * J - pole * M`:
///
/// ```
/// use num_complex::Complex64;
/// use ormatex::ode_sys::WopCoeffs;
///
/// let pole = Complex64::new(2.0, 3.0);
/// let h = Complex64::new(0.25, 0.0);
/// let wop_coeffs = WopCoeffs { mass: -pole, jacobian: h };
/// assert_eq!(wop_coeffs.mass, Complex64::new(-2.0, -3.0));
/// assert_eq!(WopCoeffs::implicit(pole).jacobian, -pole);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WopCoeffs<T = f64> {
    /// Coefficient of the mass matrix (identity when absent).
    pub mass: T,
    /// Signed coefficient of the right-hand-side Jacobian.
    pub jacobian: T,
}

impl<T: ConstOne + ConstZero> WopCoeffs<T> {
    /// An explicit stage's mass solve.
    pub const MASS: Self = Self {
        mass: T::ONE,
        jacobian: T::ZERO,
    };
    /// An unshifted Newton solve.
    pub const JACOBIAN: Self = Self {
        mass: T::ZERO,
        jacobian: T::ONE,
    };
}

impl<T: ConstOne + Neg<Output = T>> WopCoeffs<T> {
    /// `M - dt_a * J`, where `dt_a` includes the integration coefficient.
    pub fn implicit(dt_a: T) -> Self {
        Self {
            mass: T::ONE,
            jacobian: -dt_a,
        }
    }
}

/// A Newton operator that owns its Jacobian and borrows the stage's mass
/// operator. The residual and every Newton iteration use the same `M(t)`.
#[derive(Debug)]
pub struct ShiftedLinOp<'a> {
    jacobian: Box<dyn LinOp<f64> + 'a>,
    mass: Option<&'a dyn LinOp<f64>>,
    wop_coeffs: WopCoeffs,
}

impl<'a> ShiftedLinOp<'a> {
    /// Form a linear combination of `jacobian` and `mass` (`None` means identity).
    pub fn new(
        jacobian: Box<dyn LinOp<f64> + 'a>,
        mass: Option<&'a dyn LinOp<f64>>,
        wop_coeffs: WopCoeffs,
    ) -> Self {
        Self {
            jacobian,
            mass: mass.filter(|_| wop_coeffs.mass != 0.0),
            wop_coeffs,
        }
    }

    /// Coefficients used by this operator, also passed to the linear solver.
    pub fn wop_coeffs(&self) -> WopCoeffs {
        self.wop_coeffs
    }
}

impl LinOp<f64> for ShiftedLinOp<'_> {
    fn nrows(&self) -> usize {
        self.jacobian.nrows()
    }
    fn ncols(&self) -> usize {
        self.jacobian.ncols()
    }

    fn apply_scratch(&self, cols: usize, par: Par) -> StackReq {
        let jac = self.jacobian.apply_scratch(cols, par);
        match self.mass {
            Some(m) => jac.or(faer::linalg::temp_mat_scratch::<f64>(self.nrows(), cols)
                .and(m.apply_scratch(cols, par))),
            None => jac,
        }
    }

    fn apply(&self, mut out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        if self.wop_coeffs.jacobian == 0.0 {
            out.fill(0.0);
        } else {
            self.jacobian.apply(out.rb_mut(), rhs, par, stack);
            out *= self.wop_coeffs.jacobian;
        }
        if let Some(mass) = self.mass {
            let (mut mv, scratch) =
                faer::linalg::temp_mat_zeroed::<f64, _, _>(self.nrows(), rhs.ncols(), stack);
            let mut mv = mv.as_mat_mut();
            mass.apply(mv.rb_mut(), rhs, par, scratch);
            faer::zip!(out, mv.as_ref()).for_each(|faer::unzip!(y, v)| *y += self.wop_coeffs.mass * *v);
        } else if self.wop_coeffs.mass != 0.0 {
            faer::zip!(out, rhs).for_each(|faer::unzip!(y, v)| *y += self.wop_coeffs.mass * *v);
        }
    }

    fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        self.apply(out, rhs, par, stack);
    }
}

/// Wrapper to scale a linear operator.
pub struct ScaledLinOp<'a> {
    inner_lop: &'a dyn LinOp<f64>,
    scale: f64,
}

impl<'a> fmt::Debug for ScaledLinOp<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scale={:?}\n", self.scale)
    }
}

impl<'a> LinOp<f64> for ScaledLinOp<'a> {
    fn apply_scratch(&self, rhs_ncols: usize, parallelism: Par) -> StackReq {
        self.inner_lop.apply_scratch(rhs_ncols, parallelism)
    }

    /// Number of rows in the linop
    fn nrows(&self) -> usize {
        self.inner_lop.nrows()
    }

    /// Number of cols in the linop
    fn ncols(&self) -> usize {
        self.inner_lop.ncols()
    }

    fn apply(
        &self,
        mut out: MatMut<f64>,
        rhs: MatRef<f64>,
        parallelism: Par,
        stack: &mut MemStack,
    ) {
        self.inner_lop.apply(out.as_mut(), rhs, parallelism, stack);
        faer::zip!(out.rb_mut()).for_each(|faer::unzip!(y)| *y = self.scale * *y);
    }

    fn conj_apply(
        &self,
        mut out: MatMut<'_, f64>,
        rhs: MatRef<'_, f64>,
        parallelism: Par,
        stack: &mut MemStack,
    ) {
        self.inner_lop.conj_apply(out.as_mut(), rhs, parallelism, stack);
        faer::zip!(out.rb_mut()).for_each(|faer::unzip!(y)| *y = self.scale * *y);
    }
}


/// Matrix-free finite difference Jacobian linear operator.
///
/// The Jacobian $J = \partial f / \partial x$ evaluated at the stored point
/// $(t, x)$ is never formed. Each product is approximated by a forward difference
///
/// $$ J v \approx \frac{f(t, x + h v) - f(t, x)}{h},
/// \qquad h = \sqrt{\epsilon_{\mathrm{mach}}}
/// \frac{\max(1, \Vert x\Vert_\infty)}{\Vert v\Vert_\infty} $$
///
/// One extra rhs evaluation is needed per nonzero direction. A zero direction
/// returns a zero product. The mass matrix is not used by this operator.
pub struct FdJacLinOp<'a, S: OdeSys + ?Sized = dyn OdeSys + 'a> {
    t: f64,
    x: Mat<f64>,
    frhs: &'a S,
    frhs_x: Mat<f64>,
}

impl<'a, S: OdeSys + ?Sized> FdJacLinOp<'a, S> {
    /// Create a new finite difference based jacobian linear operator.
    ///
    /// Evaluates the system rhs once at $(t, x)$ and caches it.
    ///
    /// # Arguments
    ///
    /// * `t` - time at which to evaluate the jacobian
    /// * `x` - current system state about which to evaluate the jacobian
    /// * `frhs` - system rhs
    pub fn new(t: f64, x: Mat<f64>, frhs: &'a S) -> Self {
        let frhs_x = frhs.frhs(t, x.as_ref());
        Self { t, x, frhs, frhs_x }
    }

    /// Reset point about which to linearize.
    ///
    /// Re-evaluates and caches the system rhs at the new point.
    ///
    /// # Arguments
    ///
    /// * `t` - time at which to evaluate the jacobian
    /// * `x` - current system state about which to evaluate the jacobian
    pub fn set_op_x(&mut self, t: f64, x: Mat<f64>) {
        self.t = t;
        self.x = x;
        self.frhs_x = self.frhs.frhs(t, self.x.as_ref());
    }
}

impl<S: OdeSys + ?Sized> fmt::Debug for FdJacLinOp<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "t={:?}, \n State x={:?} \n f_rhs(x)={:?} \n",
            self.t, self.x, self.frhs_x
        )
    }
}

impl<S: OdeSys + ?Sized> LinOp<f64> for FdJacLinOp<'_, S> {
    fn apply_scratch(&self, rhs_ncols: usize, parallelism: Par) -> StackReq {
        let _ = parallelism;
        let _ = rhs_ncols;
        StackReq::empty()
    }

    /// Number of rows in the linop
    fn nrows(&self) -> usize {
        self.x.nrows()
    }

    /// Number of cols in the linop
    fn ncols(&self) -> usize {
        self.x.nrows()
    }

    /// Apply linear operator to vec or mat. Stores result in `out`.
    ///
    /// # Arguments
    ///
    /// * `out` - output
    /// * `rhs` - target to apply linop to
    /// * `parallelism` - faer parallelism (unused)
    /// * `stack` - faer scratch memory (unused)
    fn apply(
        &self,
        mut out: MatMut<f64>,
        rhs: MatRef<f64>,
        parallelism: Par,
        stack: &mut MemStack,
    ) {
        // unused
        _ = parallelism;
        _ = stack;

        for j in 0..out.ncols() {
            let direction = rhs.col(j).as_mat();
            let j_v = forward_difference_jvp(
                self.x.as_ref(),
                direction,
                self.frhs_x.as_ref(),
                |perturbed| self.frhs.frhs(self.t, perturbed),
            );
            out.as_mut().col_mut(j).copy_from(j_v.col(0));
        }
    }

    fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, stack: &mut MemStack) {
        self.apply(out, rhs, par, stack);
    }
}

/// Interface describing an ODE system, implemented by the user.
///
/// A system represents the initial value problem
///
/// $$ M(t) \thinspace \frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0 $$
///
/// where $y \in \mathbb{R}^n$ is the state, $f$ is the right hand side
/// (see [`OdeSys::frhs`]) and $M$ is an optional mass matrix (see
/// [`OdeSys::fmass`]; the identity by default).
///
/// Only [`OdeSys::frhs`] is required. Override [`OdeSys::fjac`] to provide an
/// analytic Jacobian instead of finite differences, and [`OdeSys::fmass`]
/// for a non-identity mass matrix. Returned operators may borrow the system.
///
/// The implicit integrators support a mass matrix; the explicit and exponential
/// integrators ignore it and integrate $y^\prime = f(t, y)$. See [`OdeSys::fmass`].
///
/// State vectors are `faer` matrices with $n$ rows. Integrators use a single
/// column.
///
/// # Example
///
/// A linear decay system $dy/dt = -k y$ using a finite difference Jacobian:
///
/// ```
/// use faer::prelude::*;
/// use ormatex::ode_sys::OdeSys;
///
/// struct Decay {
///     k: f64,
/// }
///
/// impl OdeSys for Decay {
///     fn frhs(&self, _t: f64, x: MatRef<f64>) -> Mat<f64> {
///         Scale(-self.k) * x
///     }
/// }
/// ```
pub trait OdeSys: Sync + Send {
    /// Evaluate the right hand side $f(t, y)$ of the system.
    ///
    /// # Arguments
    ///
    /// * `t` - the current time
    /// * `x` - the current state $y$ ($n$ rows)
    ///
    /// # Returns
    ///
    /// The value $f(t, y)$, a matrix of the same shape as `x`.
    fn frhs(&self, t: f64, x: MatRef<f64>) -> Mat<f64>;

    /// Return the Jacobian $J = \partial f / \partial y$ of the system at $(t, y)$
    /// as a matrix-free linear operator.
    ///
    /// Implement this with an analytic Jacobian where possible. Otherwise
    /// [`get_fd_jac`] provides a finite difference approximation based on
    /// [`OdeSys::frhs`].
    ///
    /// # Arguments
    ///
    /// * `t` - the current time
    /// * `x` - the current state
    ///
    /// # Returns
    ///
    /// A boxed linear operator $J$ that applies the Jacobian to vectors.
    fn fjac(&self, t: f64, x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + '_> {
        Box::new(FdJacLinOp::new(t, x.to_owned(), self))
    }

    /// Optional mass matrix $M$ at time `t`.
    ///
    /// When `Some(M)` is returned, the shifted Jacobian operator used by
    /// implicit integrators becomes $\gamma M + s J$ instead of $\gamma I + s J$.
    /// This lets the user solve DAE-like or FEM problems where the time
    /// derivative appears as $M \thinspace dy/dt = f(t, y)$.
    ///
    /// The default implementation returns `None`, which preserves
    /// identity-matrix behaviour.
    ///
    /// # Support in the integrators
    ///
    /// * The implicit integrators (DIRK, BDF; see [`crate::ode_implicit`]) solve
    ///   $M y^\prime = f(t, y)$ correctly, including a singular $M$ for methods
    ///   whose stages are all implicit.
    /// * The explicit (Runge-Kutta) and exponential (EPI, EXPRB) integrators
    ///   never call `fmass` and integrate $y^\prime = f(t, y)$. To use them with
    ///   a nonsingular mass matrix, fold $M^{-1}$ into [`OdeSys::frhs`] and
    ///   [`OdeSys::fjac`] and return `None` here.
    ///
    /// # Arguments
    ///
    /// * `t` - the current time
    ///
    /// # Returns
    ///
    /// `Some(M)` as a boxed linear operator, or `None` for the identity.
    fn fmass(&self, _t: f64) -> Option<Box<dyn LinOp<f64> + '_>> {
        None
    }
}

/// Obtain a finite difference jacobian operator of a system at a given operating point.
///
/// Returns an [`FdJacLinOp`] with scale 1 and no shift, i.e. $J v$. Evaluates
/// the system rhs once at $(t, x)$.
///
/// # Arguments
///
/// * `sys` - the ODE system
/// * `t` - time at which to evaluate the jacobian
/// * `x` - state about which to linearize
pub fn get_fd_jac<'a>(sys: &'a dyn OdeSys, t: f64, x: MatRef<f64>) -> FdJacLinOp<'a> {
    FdJacLinOp::new(t, x.to_owned(), sys)
}

#[cfg(test)]
mod test_fd_jac {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct LinearSys {
        evaluations: AtomicUsize,
    }

    impl OdeSys for LinearSys {
        fn frhs(&self, _t: f64, x: MatRef<'_, f64>) -> Mat<f64> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            faer::mat![[2.0 * x[(0, 0)]], [-x[(1, 0)]]]
        }
    }

    #[test]
    fn fd_jac_handles_zero_state_and_scaled_directions() {
        let sys = LinearSys {
            evaluations: AtomicUsize::new(0),
        };
        let zero = faer::mat![[0.0], [0.0]];
        let mut jac = get_fd_jac(&sys, 0.0, zero.as_ref());
        let tiny = f64::MIN_POSITIVE * 0.125;
        let directions = faer::mat![[0.0, 1.0, tiny, 1e300], [0.0, -0.5, -0.5 * tiny, -0.5e300]];
        let product = apply_linop(&jac, directions.as_ref());
        assert_eq!(sys.evaluations.load(Ordering::Relaxed), 4);
        for j in 0..directions.ncols() {
            assert_eq!(product[(0, j)], 2.0 * directions[(0, j)]);
            assert_eq!(product[(1, j)], -directions[(1, j)]);
        }

        jac.set_op_x(1.0, faer::mat![[1.0], [-2.0]]);
        let jac = ShiftedLinOp::new(
            Box::new(jac),
            None,
            WopCoeffs {
                mass: 3.0,
                jacobian: 2.0,
            },
        );
        let product = apply_linop(&jac, directions.as_ref().get(.., 0..2));
        assert_eq!(sys.evaluations.load(Ordering::Relaxed), 6);
        assert_eq!(product, faer::mat![[0.0, 7.0], [0.0, -0.5]]);
    }
}

#[cfg(test)]
mod test_extended_linop {
    use super::*;

    #[test]
    fn test_extended_operators_arbitrary_orders() {
        let a = faer::mat![[-1.0, 0.0], [0.0, -2.0]];
        let v0 = faer::mat![[1.0], [2.0]];
        let v1 = faer::mat![[3.0], [4.0]];
        let v2 = faer::mat![[5.0], [6.0]];
        let vb = vec![v0.as_ref(), v1.as_ref(), v2.as_ref(), v1.as_ref()];
        let ks = vec![2, 0, 2, 0];
        let owned = ExtendedLinOp::new(0.5, Box::new(a.clone()), &vb, &ks);
        let borrowed = DynRefExtendedLinOp::new(0.5, &a, &vb, &ks);
        assert_eq!(owned.inner_lop().nrows(), 2);
        assert_eq!(borrowed.inner_lop().nrows(), 2);
        assert_eq!(owned.nrows(), 4);
        assert_eq!(borrowed.bmat[(0, 0)], 6.0);
        assert_eq!(borrowed.bmat[(1, 0)], 8.0);
        assert_eq!(borrowed.bmat[(0, 1)], 0.0);
        let (v, _) = owned.get_v(&vb);
        let (w, _) = borrowed.get_v(&vb);
        assert_eq!((v.as_ref() - w.as_ref()).norm_max(), 0.0);
        assert_eq!(w[(0, 0)], 6.0);
        assert_eq!(w[(1, 0)], 8.0);
        assert_eq!(w[(3, 0)], 1.0);
    }

    #[test]
    fn test_extended_operators_against_explicit_matrix() {
        let n = 6;
        let a = Mat::from_fn(n, n, |i, j| ((3 * i + j + 1) as f64).sin());
        for p in [0, 1, 2] {
            let vectors: Vec<_> = (0..=p)
                .map(|c| Mat::from_fn(n, 1, |r, _| (r + c + 1) as f64 / 7.0))
                .collect();
            let vb: Vec<_> = vectors.iter().map(|v| v.as_ref()).collect();
            let ks: Vec<_> = (0..=p).collect();
            for t in [0.0, -0.77, 1.0] {
                let owned = ExtendedLinOp::new(t, Box::new(a.clone()), &vb, &ks);
                let borrowed = DynRefExtendedLinOp::new(t, &a, &vb, &ks);
                assert_eq!((owned.nrows(), owned.ncols()), (n + p, n + p));
                assert_eq!((borrowed.nrows(), borrowed.ncols()), (n + p, n + p));
                let explicit = Mat::from_fn(n + p, n + p, |r, c| {
                    if r < n && c < n {
                        t * a[(r, c)]
                    } else if r < n {
                        vb[p - (c - n)][(r, 0)]
                    } else if c == r + 1 {
                        1.0
                    } else {
                        0.0
                    }
                });
                let (v, original_n) = owned.get_v(&vb);
                assert_eq!(original_n, n);
                assert_eq!((v.nrows(), v.ncols()), (n + p, 1));
                for r in 0..n + p {
                    let expected = if r < n {
                        vb[0][(r, 0)]
                    } else if r == n + p - 1 {
                        1.0
                    } else {
                        0.0
                    };
                    assert_eq!(v[(r, 0)], expected);
                }
                let (v_borrowed, _) = borrowed.get_v(&vb);
                assert_eq!((v - v_borrowed).norm_max(), 0.0);
                for nrhs in [1, 3] {
                    let rhs = Mat::from_fn(n + p, nrhs, |r, c| ((r + 2 * c + 1) as f64).cos());
                    for par in [Par::Seq, Par::rayon(4)] {
                        let mut buf = MemBuffer::new(owned.apply_scratch(nrhs, par));
                        let mut out = Mat::full(n + p, nrhs, f64::NAN);
                        owned.apply(out.as_mut(), rhs.as_ref(), par, MemStack::new(&mut buf));
                        let mut buf = MemBuffer::new(borrowed.apply_scratch(nrhs, par));
                        let mut out_borrowed = Mat::full(n + p, nrhs, f64::NAN);
                        borrowed.apply(
                            out_borrowed.as_mut(),
                            rhs.as_ref(),
                            par,
                            MemStack::new(&mut buf),
                        );
                        assert!((out.as_ref() - out_borrowed).norm_max() < 1e-12);
                        assert!((out - explicit.as_ref() * rhs.as_ref()).norm_max() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn test_get_v_strided_v0() {
        let n = 7;
        // a transposed row is an n x 1 view with a non-unit row stride
        let src = Mat::from_fn(3, n, |r, c| (10 * r + c + 1) as f64);
        let v0 = src.as_ref().get(1..2, ..).transpose();
        assert!(v0.col(0).try_as_col_major().is_none());
        for p in [0, 1, 3] {
            let extra: Vec<_> = (0..p)
                .map(|c| Mat::from_fn(n, 1, |r, _| (r * (c + 2)) as f64))
                .collect();
            let mut vb = vec![v0];
            vb.extend(extra.iter().map(|v| v.as_ref()));
            let a = Mat::<f64>::identity(n, n);
            let ks: Vec<_> = (0..vb.len()).collect();
            let (v, original_n) = DynRefExtendedLinOp::new(1.0, &a, &vb, &ks).get_v(&vb);
            assert_eq!(original_n, n);
            assert_eq!(v.nrows(), n + p);
            for r in 0..n + p {
                let expected = if r < n {
                    v0[(r, 0)]
                } else if r == n + p - 1 {
                    1.0
                } else {
                    0.0
                };
                assert_eq!(v[(r, 0)], expected);
            }
        }
    }
}
