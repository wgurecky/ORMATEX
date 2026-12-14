/*
 * Copyright(c) 2025,2026 UT-Battelle, LLC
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
//! Builder for exponential time integrators and their phi-function evaluators.
//!
//! Provides [`ExponentialMethod`] (EPI and exponential Rosenbrock schemes),
//! the evaluator options [`KrylovOptions`], [`LejaOptions`], [`TaylorOptions`],
//! and [`CauchyOptions`] (selected through [`ExponentialEvaluator`]), and
//! [`ExponentialIntegratorBuilder`], which validates the configuration and
//! constructs a boxed [`crate::ode_epirk::EpirkIntegrator`] or
//! [`crate::ode_exprb::ExprbIntegrator`].
//!
//! Exponential integrators advance $y^\prime  = f(t, y)$ by linearizing about the
//! current state with Jacobian $J$ and evaluating products of
//! $\exp(J h)$ and $\varphi_k(J h)$ with vectors, where
//! $\varphi_0(z) = e^z$ and $\varphi_{k+1}(z) = (\varphi_k(z) - 1/k!)/z$. The
//! evaluator options control how those products are approximated.
//!
//! # References
//!
//! * Hochbruck, M., Ostermann, A. Exponential integrators. Acta Numerica 19
//!   (2010) 209-286. doi:10.1017/S0962492910000048
//! * Tokman, M. Efficient integration of large stiff systems of ODEs with
//!   exponential propagation iterative (EPI) methods. J. Comput. Phys. 213
//!   (2006) 748-776. doi:10.1016/j.jcp.2005.08.032
//! * Hochbruck, M., Ostermann, A., Schweitzer, J. Exponential Rosenbrock-type
//!   methods. SIAM J. Numer. Anal. 47(1) (2009) 786-803.
//!   doi:10.1137/080717717
//! * Gaudreault, S., Pudykiewicz, J. A. An efficient exponential time
//!   integration method for the numerical solution of the shallow water
//!   equations on the sphere. J. Comput. Phys. 322 (2016) 827-848.
//! * Saad, Y. Analysis of some Krylov subspace approximations to the matrix
//!   exponential operator. SIAM J. Numer. Anal. 29(1) (1992) 209-228.
//! * Caliari, M., Vianello, M., Bergamaschi, L. Interpolating discrete
//!   advection-diffusion propagators at Leja sequences. J. Comput. Appl. Math.
//!   172(1) (2004) 79-99.
//! * Caliari, M., Cassini, F., Zivcovich, F. BAMPHI: matrix-free and
//!   transpose-free action of linear combinations of phi-functions from
//!   exponential integrators. J. Comput. Appl. Math. 423 (2023) 114973.
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use faer::matrix_free::LinOp;
use faer::prelude::*;
use faer::Par;

use crate::matexp_cauchy;
use crate::matexp_krylov::KrylovExpm;
use crate::matexp_leja::{
    LejaEllipseAdapterArnoldiIOM, LejaEllipseAdapterStatic, LejaPhiEval, LejaPoints,
};
use crate::matexp_operator_cauchy::{
    self, CauchyLinearSolver, CauchySolverOptions, ComplexPrecond, ComplexPrecondBuilder,
    OperatorCauchyExpm,
};
use crate::matexp_pade::PadeExpm;
use crate::matexp_taylor::{TaylorExpm, TaylorBandedExpm};
use crate::matexp_traits::{DensePhikvEvaluator, LinOpPhikvEvaluator};
use crate::ode_epirk::EpirkIntegrator;
use crate::ode_exprb::ExprbIntegrator;
use crate::ode_sys::StepError;

use crate::integrator_builder::{
    nonnegative_f64, positive_f64, BuiltIntegrator, IntegratorBuildError,
};

/// Exponential time integration methods available from
/// [`ExponentialIntegratorBuilder`].
///
/// The name accepted by `FromStr` (case insensitive) is the lower case variant
/// name, for example `epi2`.
///
/// # References
///
/// * Tokman, M. Efficient integration of large stiff systems of ODEs with
///   exponential propagation iterative (EPI) methods. J. Comput. Phys. 213
///   (2006) 748-776. doi:10.1016/j.jcp.2005.08.032
/// * Hochbruck, M., Ostermann, A., Schweitzer, J. Exponential Rosenbrock-type
///   methods. SIAM J. Numer. Anal. 47(1) (2009) 786-803.
///   doi:10.1137/080717717
/// * Gaudreault, S., Pudykiewicz, J. A. J. Comput. Phys. 322 (2016) 827-848.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExponentialMethod {
    /// EPI2, order 2 (family: exponential propagation iterative, EPI).
    ///
    /// Single stage, one-step method: $y_{n+1} = y_n + h \varphi_1(h J_n) f(y_n)$.
    Epi2,
    /// Exponential Rosenbrock-Euler, order 2 (family: exponential Rosenbrock).
    ///
    /// Single stage. In this crate it uses the same update, and the same
    /// integrator type, as `Epi2`.
    Exprb2,
    /// EPI3, order 3 (family: EPI).
    ///
    /// Two-step method that uses the previous accepted state to form the
    /// nonlinear remainder. The first step, when no previous state exists, is
    /// taken with the order 2 update.
    Epi3,
    /// Exponential Rosenbrock method of order 3 with an embedded order 2
    /// error estimate (exprb32; family: exponential Rosenbrock).
    ///
    /// Two stages, one-step method. The step result carries an error
    /// estimate from the difference of the two stage solutions.
    Exprb3,
}

impl FromStr for ExponentialMethod {
    type Err = IntegratorBuildError;

    fn from_str(method: &str) -> Result<Self, Self::Err> {
        match method.to_ascii_lowercase().as_str() {
            "epi2" => Ok(Self::Epi2),
            "exprb2" => Ok(Self::Exprb2),
            "epi3" => Ok(Self::Epi3),
            "exprb3" => Ok(Self::Exprb3),
            _ => Err(IntegratorBuildError::new(format!(
                "unsupported exponential time integration method: {method}"
            ))),
        }
    }
}

impl ExponentialMethod {
    /// Lower case method name expected by the integrator constructors.
    fn name(self) -> &'static str {
        match self {
            Self::Epi2 => "epi2",
            Self::Exprb2 => "exprb2",
            Self::Epi3 => "epi3",
            Self::Exprb3 => "exprb3",
        }
    }
}

/// Dense matrix exponential and phi-function method used inside the Krylov
/// subspace by [`KrylovOptions`].
///
/// The Krylov method reduces the problem to a small dense Hessenberg matrix
/// $H$ and evaluates $\varphi_k(H)$ with one of these methods. Default:
/// `Pade`.
///
/// # References
///
/// * Higham, N. J. The scaling and squaring method for the matrix exponential
///   revisited. SIAM J. Matrix Anal. Appl. 26(4) (2005) 1179-1193.
///   doi:10.1137/04061101X
/// * Pusa, M. Rational approximations to the matrix exponential in burnup
///   calculations. Nucl. Sci. Eng. 169(2) (2011) 155-167.
///   doi:10.13182/NSE10-81
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseExpmMethod {
    /// Taylor series approximation with scaling and squaring.
    /// Name: `taylor`.
    Taylor,
    /// Bandwidth aware Taylor series approximation with scaling and squaring.
    /// Name: `taylorb`.
    TaylorB,
    /// Pade approximation with scaling and squaring (up to 12 squarings).
    /// Name: `pade`.
    Pade,
    /// Contour integral rational approximation, CRAM of order 8
    /// (Chebyshev rational approximation method, 4 upper-half-plane poles).
    /// Name: `cram_8`.
    Cram8,
    /// Contour integral rational approximation, CRAM of order 12
    /// (Chebyshev rational approximation method, 6 upper-half-plane poles).
    /// Name: `cram_12`.
    Cram12,
    /// Contour integral rational approximation, CRAM of order 16
    /// (Chebyshev rational approximation method, 8 upper-half-plane poles).
    /// Names: `cram`, `cram_16`.
    Cram16,
    /// Contour integral rational approximation on a parabolic contour of
    /// order 24. Name: `parabolic`.
    Parabolic,
}

impl Default for DenseExpmMethod {
    fn default() -> Self {
        Self::Pade
    }
}

impl FromStr for DenseExpmMethod {
    type Err = IntegratorBuildError;

    fn from_str(method: &str) -> Result<Self, Self::Err> {
        match method.to_ascii_lowercase().as_str() {
            "pade" => Ok(Self::Pade),
            "taylor" => Ok(Self::Taylor),
            "taylorb" => Ok(Self::TaylorB),
            "cram_8" => Ok(Self::Cram8),
            "cram_12" => Ok(Self::Cram12),
            "cram" | "cram_16" => Ok(Self::Cram16),
            "parabolic" => Ok(Self::Parabolic),
            _ => Err(IntegratorBuildError::new(format!(
                "unsupported dense exponential method: {method}"
            ))),
        }
    }
}

/// Options for the Krylov subspace phi-function evaluator.
///
/// The action of $\varphi_k(hA)$ on a vector is approximated in the Krylov
/// subspace $\mathcal K_m(A, v)$ built by Arnoldi iteration. The default
/// values (see the `Default` impl) are: dense method `Pade`, `m = 100`,
/// `max_dim = 300`, `iom = 2`, `max_substeps = 0`, `tol = 1e-8`,
/// `dense_par = Par::Seq`.
///
/// Options are validated when the integrator is built; see
/// [`ExponentialIntegratorBuilder::build`].
///
/// # References
///
/// * Saad, Y. Analysis of some Krylov subspace approximations to the matrix
///   exponential operator. SIAM J. Numer. Anal. 29(1) (1992) 209-228.
/// * Caliari, M., Cassini, F., Zivcovich, F. BAMPHI: matrix-free and
///   transpose-free action of linear combinations of phi-functions from
///   exponential integrators. J. Comput. Appl. Math. 423 (2023) 114973.
#[derive(Clone, Debug)]
pub struct KrylovOptions {
    dense_method: DenseExpmMethod,
    m: usize,
    max_dim: usize,
    iom: usize,
    max_substeps: usize,
    tol: f64,
    dense_par: Par,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            dense_method: DenseExpmMethod::TaylorB,
            m: 100,
            max_dim: 300,
            iom: 2,
            max_substeps: 0,
            tol: 1e-8,
            dense_par: Par::Seq,
        }
    }
}

impl KrylovOptions {
    /// Set the dense matrix exponential method used on the projected matrix.
    ///
    /// Default: [`DenseExpmMethod::Pade`].
    ///
    /// # Arguments
    ///
    /// * `dense_method` - dense exponential and phi-function method
    pub fn with_dense_method(mut self, dense_method: DenseExpmMethod) -> Self {
        self.dense_method = dense_method;
        self
    }

    /// Set the initial Krylov subspace dimension.
    ///
    /// Default: `100`. Valid range: $1 \le m \le$ `max_dim`, checked by
    /// [`ExponentialIntegratorBuilder::build`]. The subspace dimension may be
    /// increased adaptively up to `max_dim` if the tolerance is not met. Note
    /// that the evaluator is currently created with an initial dimension of
    /// `min(m, 50)`, so values of `m` above 50 have no additional effect on the
    /// starting dimension.
    ///
    /// # Arguments
    ///
    /// * `m` - initial Krylov subspace dimension
    pub fn with_m(mut self, m: usize) -> Self {
        self.m = m;
        self
    }

    /// Set the maximum Krylov subspace dimension.
    ///
    /// Default: `100`. Valid range: `max_dim` $\ge 1$ and `max_dim` $\ge$ `m`,
    /// checked by [`ExponentialIntegratorBuilder::build`]. This also sets the
    /// size of the preallocated Arnoldi storage.
    ///
    /// # Arguments
    ///
    /// * `max_dim` - maximum Krylov subspace dimension
    pub fn with_max_dim(mut self, max_dim: usize) -> Self {
        self.max_dim = max_dim;
        self
    }

    /// Set the incomplete orthogonalization depth of the Arnoldi iteration.
    ///
    /// Each new basis vector is orthogonalized against the `iom` most recent
    /// basis vectors, including the current one (as in KIOPS). Default: `2`.
    /// Valid range: `iom` $\ge 1$, checked by
    /// [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `iom` - incomplete orthogonalization depth
    pub fn with_iom(mut self, iom: usize) -> Self {
        self.iom = iom;
        self
    }

    /// Set the number of substeps used to evaluate one exponential.
    ///
    /// Default: `0`, which means no substepping (a single Krylov
    /// approximation over the full step). A value $N > 0$ evaluates the
    /// product in $N$ equal substeps of size $h / N$, each with the same
    /// tolerance. Any `usize` value is accepted.
    ///
    /// # Arguments
    ///
    /// * `max_substeps` - number of substeps, or 0 to disable substepping
    pub fn with_max_substeps(mut self, max_substeps: usize) -> Self {
        self.max_substeps = max_substeps;
        self
    }

    /// Set the convergence tolerance of the Krylov approximation.
    ///
    /// Default: `1e-8`. Valid range: finite and strictly positive, checked by
    /// [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `tol` - Krylov error tolerance
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set the parallelism of the dense phi-function evaluation of the
    /// projected (Hessenberg) matrix.
    ///
    /// Default: `Par::Seq`. The projected matrix is small (at most `max_dim`
    /// rows), so threads rarely pay off, and a threaded setting can
    /// oversubscribe cores for matrices of a few hundred rows. This setting
    /// does not affect the Arnoldi iteration or the product of the Krylov
    /// basis with the dense result, which use faer's global parallelism.
    ///
    /// # Arguments
    ///
    /// * `dense_par` - faer parallelism for the dense evaluator
    pub fn with_dense_par(mut self, dense_par: Par) -> Self {
        self.dense_par = dense_par;
        self
    }

    /// Check the Krylov options.
    ///
    /// # Errors
    ///
    /// Returns an error if `tol` is not finite and positive, `max_dim` is 0,
    /// `m` is 0, `m` is greater than `max_dim`, or `iom` is 0.
    fn validate(&self) -> Result<(), IntegratorBuildError> {
        positive_f64("Krylov tolerance", self.tol)?;
        if self.max_dim == 0 {
            return Err(IntegratorBuildError::new(
                "Krylov max_dim must be positive",
            ));
        }
        if self.m == 0 || self.m > self.max_dim {
            return Err(IntegratorBuildError::new(
                "Krylov m must be positive and no greater than max_dim",
            ));
        }
        if self.iom == 0 {
            return Err(IntegratorBuildError::new("Krylov iom must be at least 1"));
        }
        Ok(())
    }

    fn evaluator(&self) -> KrylovExpm {
        let dense: Box<dyn DensePhikvEvaluator> = match self.dense_method {
            DenseExpmMethod::Taylor => Box::new(TaylorExpm::new(16)),
            DenseExpmMethod::TaylorB => Box::new(TaylorBandedExpm::new(16, 1, self.iom-1)),
            DenseExpmMethod::Pade => Box::new(PadeExpm::new(12)),
            DenseExpmMethod::Cram8 => Box::new(matexp_cauchy::gen_cram_expm(8)),
            DenseExpmMethod::Cram12 => Box::new(matexp_cauchy::gen_cram_expm(12)),
            DenseExpmMethod::Cram16 => Box::new(matexp_cauchy::gen_cram_expm(16)),
            DenseExpmMethod::Parabolic => Box::new(matexp_cauchy::gen_parabolic_expm(24)),
        };
        let mut krylov = KrylovExpm::new(
            dense,
            self.m.min(50),
            self.max_dim,
            self.tol,
            Some(self.iom),
        );
        krylov.set_dense_par(self.dense_par);
        krylov.set_max_substeps(self.max_substeps);
        krylov
    }
}

/// Method used to compute the divided differences (Newton polynomial
/// coefficients) for Leja and Taylor phi-function evaluators.
///
/// Default: `Phi`. The name accepted by `FromStr` is given for each variant.
///
/// # References
///
/// * Zivcovich, F. Fast and accurate computation of divided differences for
///   analytic functions, with an application to the exponential function.
///   Dolomites Res. Notes Approx. 12 (2019).
/// * Caliari, M. Accurate evaluation of divided differences for polynomial
///   interpolation of exponential integrators. Computing 80 (2007).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LejaDdMethod {
    /// Divided differences by the `dd_phi` method of Zivcovich (2019).
    /// Name: `dd_phi`.
    Phi,
    /// Divided differences from a Taylor series method, following Caliari
    /// (2007). Name: `dd_taylor`.
    Taylor,
}

impl Default for LejaDdMethod {
    fn default() -> Self {
        Self::Phi
    }
}

impl FromStr for LejaDdMethod {
    type Err = IntegratorBuildError;

    fn from_str(method: &str) -> Result<Self, Self::Err> {
        match method.to_ascii_lowercase().as_str() {
            "dd_phi" => Ok(Self::Phi),
            "dd_taylor" => Ok(Self::Taylor),
            _ => Err(IntegratorBuildError::new(format!(
                "unsupported Leja divided-difference method: {method}"
            ))),
        }
    }
}

impl LejaDdMethod {
    /// Method name string expected by the Leja evaluator.
    fn name(self) -> &'static str {
        match self {
            Self::Phi => "dd_phi",
            Self::Taylor => "dd_taylor",
        }
    }
}

/// Spectrum bounds used to scale and shift the Leja interpolation points.
///
/// The spectrum of the (scaled) Jacobian is enclosed by an ellipse described
/// by three numbers: `a` is the minimum real part of the eigenvalues, `b` is
/// the maximum real part, and `c` is the maximum magnitude of the imaginary
/// part. Valid bounds are finite with `a <= b` and `c >= 0`; this is checked
/// by [`ExponentialIntegratorBuilder::build`]. The default is an `Adaptive`
/// spectrum with `a = -1`, `b = 0`, `c = 1`, `spec_tol = 1e-8`,
/// `spec_iter = 20`, `iom = 2` and `safety_factor = 1.05`.
#[derive(Clone, Debug, PartialEq)]
pub enum LejaSpectrum {
    /// Fixed spectrum bounds that are never updated.
    Static {
        /// Minimum real part of the spectrum.
        a: f64,
        /// Maximum real part of the spectrum.
        b: f64,
        /// Maximum magnitude of the imaginary part of the spectrum.
        c: f64,
    },
    /// Spectrum bounds re-estimated from the operator by Arnoldi iteration.
    Adaptive {
        /// Initial minimum real part of the spectrum.
        a: f64,
        /// Initial maximum real part of the spectrum.
        b: f64,
        /// Initial maximum magnitude of the imaginary part of the spectrum.
        c: f64,
        /// Tolerance on the change of the operator norm estimate that triggers
        /// re-estimation of the bounds. Valid range: finite and $\ge 0$.
        spec_tol: f64,
        /// Maximum number of Arnoldi iterations used to estimate the
        /// spectrum. Not range checked by `build()`.
        spec_iter: usize,
        /// Incomplete orthogonalization depth of the Arnoldi iteration used
        /// to estimate the spectrum. Not range checked by `build()`.
        iom: usize,
        /// Factor applied to the estimated `a` and `c` bounds to enlarge the
        /// ellipse. Valid range: finite and strictly positive.
        safety_factor: f64,
    },
}

impl Default for LejaSpectrum {
    fn default() -> Self {
        Self::Adaptive {
            a: -1.0,
            b: 0.0,
            c: 1.0,
            spec_tol: 1.0e-8,
            spec_iter: 20,
            iom: 2,
            safety_factor: 1.05,
        }
    }
}

impl LejaSpectrum {
    /// Create fixed spectrum bounds.
    ///
    /// # Arguments
    ///
    /// * `a` - minimum real part of the spectrum
    /// * `b` - maximum real part of the spectrum, `a <= b`
    /// * `c` - maximum magnitude of the imaginary part, `c >= 0`
    pub fn static_bounds(a: f64, b: f64, c: f64) -> Self {
        Self::Static { a, b, c }
    }

    /// Create adaptive spectrum bounds estimated by Arnoldi iteration.
    ///
    /// # Arguments
    ///
    /// * `a` - initial minimum real part of the spectrum
    /// * `b` - initial maximum real part of the spectrum, `a <= b`
    /// * `c` - initial maximum magnitude of the imaginary part, `c >= 0`
    /// * `spec_tol` - tolerance that triggers re-estimation, finite and $\ge 0$
    /// * `spec_iter` - maximum number of Arnoldi iterations for the estimate
    /// * `iom` - incomplete orthogonalization depth for the estimate
    /// * `safety_factor` - factor applied to the estimated bounds, finite and $> 0$
    pub fn adaptive(
        a: f64,
        b: f64,
        c: f64,
        spec_tol: f64,
        spec_iter: usize,
        iom: usize,
        safety_factor: f64,
    ) -> Self {
        Self::Adaptive {
            a,
            b,
            c,
            spec_tol,
            spec_iter,
            iom,
            safety_factor,
        }
    }

    /// The `(a, b, c)` bounds of either variant.
    fn bounds(&self) -> (f64, f64, f64) {
        match self {
            Self::Static { a, b, c } | Self::Adaptive { a, b, c, .. } => (*a, *b, *c),
        }
    }

    /// Check the spectrum bounds.
    ///
    /// # Errors
    ///
    /// Returns an error if `a`, `b` or `c` is not finite, `a > b`, or
    /// `c < 0`. For `Adaptive`, also if `spec_tol` is not finite and
    /// non-negative or `safety_factor` is not finite and positive.
    fn validate(&self) -> Result<(), IntegratorBuildError> {
        let (a, b, c) = self.bounds();
        if !a.is_finite() || !b.is_finite() || !c.is_finite() || a > b || c < 0.0 {
            return Err(IntegratorBuildError::new(
                "invalid Leja spectrum bounds",
            ));
        }
        if let Self::Adaptive {
            spec_tol,
            safety_factor,
            ..
        } = self
        {
            nonnegative_f64("Leja spectrum tolerance", *spec_tol)?;
            positive_f64("Leja spectrum safety factor", *safety_factor)?;
        }
        Ok(())
    }
}

/// Options for the Leja point phi-function evaluator.
///
/// The action of $\varphi_k(hA)$ on a vector is approximated by a Newton
/// interpolation polynomial at Leja points (complex conjugate Leja point
/// method, CLaPM), which needs only matrix-vector products. The default values
/// (see the `Default` impl) are: `m = 100`, `max_substeps = 0`, `tol = 1e-8`,
/// `dd_method = LejaDdMethod::Phi`, `krylov_reuse = false`, and the default
/// [`LejaSpectrum`].
///
/// Options are validated when the integrator is built; see
/// [`ExponentialIntegratorBuilder::build`].
///
/// # References
///
/// * Caliari, M., Vianello, M., Bergamaschi, L. Interpolating discrete
///   advection-diffusion propagators at Leja sequences. J. Comput. Appl. Math.
///   172(1) (2004) 79-99.
/// * Zivcovich, F. Fast and accurate computation of divided differences for
///   analytic functions, with an application to the exponential function.
///   Dolomites Res. Notes Approx. 12 (2019).
#[derive(Clone, Debug)]
pub struct LejaOptions {
    m: usize,
    max_substeps: usize,
    tol: f64,
    dd_method: LejaDdMethod,
    krylov_reuse: bool,
    spectrum: LejaSpectrum,
}

impl Default for LejaOptions {
    fn default() -> Self {
        Self {
            m: 100,
            max_substeps: 0,
            tol: 1e-8,
            dd_method: LejaDdMethod::default(),
            krylov_reuse: false,
            spectrum: LejaSpectrum::default(),
        }
    }
}

impl LejaOptions {
    /// Set the maximum degree of the Leja interpolation polynomial.
    ///
    /// Default: `100`. Valid range: $m \ge 1$ (and `m + 2` must not overflow),
    /// checked by [`ExponentialIntegratorBuilder::build`]. Values above 800
    /// are clamped to 800 by the evaluator.
    ///
    /// # Arguments
    ///
    /// * `m` - maximum polynomial degree
    pub fn with_m(mut self, m: usize) -> Self {
        self.m = m;
        self
    }

    /// Set the number of substeps used to evaluate one exponential.
    ///
    /// Default: `0`, which means no substepping (a single polynomial over the
    /// full step). A value $N > 0$ evaluates the product in $N$ equal
    /// substeps of size $h / N$. Any `usize` value is accepted.
    ///
    /// # Arguments
    ///
    /// * `max_substeps` - number of substeps, or 0 to disable substepping
    pub fn with_max_substeps(mut self, max_substeps: usize) -> Self {
        self.max_substeps = max_substeps;
        self
    }

    /// Set the convergence tolerance of the Leja polynomial.
    ///
    /// Default: `1e-8`. Valid range: finite and strictly positive, checked by
    /// [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `tol` - polynomial approximation tolerance
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set the divided difference method.
    ///
    /// Default: [`LejaDdMethod::Phi`].
    ///
    /// # Arguments
    ///
    /// * `dd_method` - divided difference method
    pub fn with_dd_method(mut self, dd_method: LejaDdMethod) -> Self {
        self.dd_method = dd_method;
        self
    }

    /// Enable or disable re-use of Krylov (Arnoldi) information in the
    /// Leja polynomial evaluation.
    ///
    /// When enabled, information from the spectrum estimation is re-used,
    /// for example the Ritz values as interpolation points. Default: `false`.
    ///
    /// # Arguments
    ///
    /// * `krylov_reuse` - `true` to re-use Krylov information
    pub fn with_krylov_reuse(mut self, krylov_reuse: bool) -> Self {
        self.krylov_reuse = krylov_reuse;
        self
    }

    /// Set the spectrum bounds used to scale the Leja points.
    ///
    /// Default: `LejaSpectrum::default()` (adaptive). See [`LejaSpectrum`] for
    /// the valid ranges, which are checked by
    /// [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `spectrum` - static or adaptive spectrum bounds
    pub fn with_spectrum(mut self, spectrum: LejaSpectrum) -> Self {
        self.spectrum = spectrum;
        self
    }

    /// Check the Leja options.
    ///
    /// # Errors
    ///
    /// Returns an error if `tol` is not finite and positive, `m` is 0, `m + 2`
    /// overflows, or the spectrum bounds are invalid.
    fn validate(&self) -> Result<(), IntegratorBuildError> {
        positive_f64("Leja tolerance", self.tol)?;
        if self.m == 0 {
            return Err(IntegratorBuildError::new("Leja m must be positive"));
        }
        self.m.checked_add(2).ok_or_else(|| {
            IntegratorBuildError::new("Leja m is too large")
        })?;
        self.spectrum.validate()
    }

    /// Validate the options and construct the Leja evaluator.
    ///
    /// # Errors
    ///
    /// Returns an error if `LejaOptions::validate` fails.
    fn evaluator(&self) -> Result<LejaPhiEval, IntegratorBuildError> {
        self.validate()?;
        let points = LejaPoints::new_from_fn("leja_circle").slice(0, self.m + 2);
        let (a, b, c) = self.spectrum.bounds();
        let adapter: Box<dyn crate::matexp_leja::GetSpectrumBounds> = match &self.spectrum {
            LejaSpectrum::Static { .. } => Box::new(LejaEllipseAdapterStatic::new(a, b, c)),
            LejaSpectrum::Adaptive {
                spec_tol,
                spec_iter,
                iom,
                safety_factor,
                ..
            } => Box::new(LejaEllipseAdapterArnoldiIOM::new(
                a,
                b,
                c,
                *spec_tol,
                *spec_iter,
                *iom,
                *safety_factor,
            )),
        };
        let mut evaluator = LejaPhiEval::new(
            points,
            self.m.min(800),
            self.tol,
            "clapm",
            self.dd_method.name(),
            self.krylov_reuse,
            adapter,
        );
        evaluator.set_max_substeps(self.max_substeps);
        Ok(evaluator)
    }
}

/// Options for the truncated Taylor series phi-function evaluator.
///
/// The action of $\varphi_k(hA)$ on a vector is approximated by a Taylor
/// polynomial, using a static spectrum ellipse to shift and scale the
/// operator. This is cheap but only accurate for small $\Vert hA\Vert $. The default
/// values (see the `Default` impl) are: `m = 100`, `tol = 1e-8`,
/// `dd_method = LejaDdMethod::Phi`, `krylov_reuse = false`, and bounds
/// `a = -1`, `b = 0`, `c = 1`.
///
/// Options are validated when the integrator is built; see
/// [`ExponentialIntegratorBuilder::build`].
#[derive(Clone, Debug)]
pub struct TaylorOptions {
    m: usize,
    tol: f64,
    dd_method: LejaDdMethod,
    krylov_reuse: bool,
    a: f64,
    b: f64,
    c: f64,
}

impl Default for TaylorOptions {
    fn default() -> Self {
        Self {
            m: 100,
            tol: 1e-8,
            dd_method: LejaDdMethod::default(),
            krylov_reuse: false,
            a: -1.0,
            b: 0.0,
            c: 1.0,
        }
    }
}

impl TaylorOptions {
    /// Set the maximum number of Taylor series terms.
    ///
    /// Default: `100`. Valid range: $m \ge 1$, checked by
    /// [`ExponentialIntegratorBuilder::build`]. Values above 800 are clamped
    /// to 800 by the evaluator.
    ///
    /// # Arguments
    ///
    /// * `m` - maximum number of terms
    pub fn with_m(mut self, m: usize) -> Self {
        self.m = m;
        self
    }

    /// Set the convergence tolerance of the Taylor series.
    ///
    /// Default: `1e-8`. Valid range: finite and strictly positive, checked by
    /// [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `tol` - series truncation tolerance
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set the divided difference method passed to the evaluator.
    ///
    /// Default: [`LejaDdMethod::Phi`]. The Taylor evaluation path does not
    /// compute divided differences, so this setting may have no effect.
    ///
    /// # Arguments
    ///
    /// * `dd_method` - divided difference method
    pub fn with_dd_method(mut self, dd_method: LejaDdMethod) -> Self {
        self.dd_method = dd_method;
        self
    }

    /// Enable or disable re-use of Krylov information, passed to the evaluator.
    ///
    /// Default: `false`.
    ///
    /// # Arguments
    ///
    /// * `krylov_reuse` - `true` to re-use Krylov information
    pub fn with_krylov_reuse(mut self, krylov_reuse: bool) -> Self {
        self.krylov_reuse = krylov_reuse;
        self
    }

    /// Set the static spectrum bounds used to shift and scale the operator.
    ///
    /// Default: `a = -1`, `b = 0`, `c = 1`. Valid range: `a`, `b`, `c` finite,
    /// `a <= b` and `c >= 0`, checked by
    /// [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `a` - minimum real part of the spectrum
    /// * `b` - maximum real part of the spectrum
    /// * `c` - maximum magnitude of the imaginary part of the spectrum
    pub fn with_bounds(mut self, a: f64, b: f64, c: f64) -> Self {
        self.a = a;
        self.b = b;
        self.c = c;
        self
    }

    /// Validate the options and construct the Taylor evaluator.
    ///
    /// # Errors
    ///
    /// Returns an error if `tol` is not finite and positive, `m` is 0, or the
    /// spectrum bounds are invalid (not finite, `a > b`, or `c < 0`).
    fn evaluator(&self) -> Result<LejaPhiEval, IntegratorBuildError> {
        positive_f64("Taylor tolerance", self.tol)?;
        if self.m == 0 {
            return Err(IntegratorBuildError::new("Taylor m must be positive"));
        }
        if !self.a.is_finite()
            || !self.b.is_finite()
            || !self.c.is_finite()
            || self.a > self.b
            || self.c < 0.0
        {
            return Err(IntegratorBuildError::new(
                "invalid Taylor spectrum bounds",
            ));
        }
        let points = LejaPoints::new(vec![0.0; self.m], vec![0.0; self.m]);
        let adapter = LejaEllipseAdapterStatic::new(self.a, self.b, self.c);
        Ok(LejaPhiEval::new(
            points,
            self.m.min(800),
            self.tol,
            "taylor",
            self.dd_method.name(),
            self.krylov_reuse,
            Box::new(adapter),
        ))
    }
}

/// Contour family (poles and weights) used by [`CauchyOptions`].
///
/// Default: [`Self::Cram16`]. The names accepted by `FromStr` (case insensitive)
/// are `"cram_8"` for CRAM of order 8, `"cram_12"` for CRAM of order 12,
/// `"cram"` / `"cram_16"` for CRAM of order 16, and `"parabolic"` for a
/// parabolic contour of order 24.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CauchyContour {
    /// Chebyshev rational approximation method of order 8 (4 upper-half-plane
    /// poles). Half the linear solves of [`Self::Cram16`] with roughly $10^{-8}$
    /// accuracy on the negative real axis.
    Cram8,
    /// Chebyshev rational approximation method of order 12 (6 upper-half-plane
    /// poles), achieving roughly $10^{-12}$ accuracy on the negative real axis.
    Cram12,
    /// Chebyshev rational approximation method of order 16 (8 upper-half-plane
    /// poles). Best suited to operators with spectrum near the negative real axis.
    Cram16,
    /// Midpoint quadrature on a parabolic contour of the given positive even
    /// order $N$ ($N/2$ upper-half-plane poles).
    Parabolic(usize),
}

impl Default for CauchyContour {
    fn default() -> Self {
        Self::Cram16
    }
}

impl FromStr for CauchyContour {
    type Err = IntegratorBuildError;

    fn from_str(contour: &str) -> Result<Self, Self::Err> {
        match contour.to_ascii_lowercase().as_str() {
            "cram_8" => Ok(Self::Cram8),
            "cram_12" => Ok(Self::Cram12),
            "cram" | "cram_16" => Ok(Self::Cram16),
            "parabolic" => Ok(Self::Parabolic(24)),
            _ => Err(IntegratorBuildError::new(format!(
                "unsupported Cauchy contour: {contour}"
            ))),
        }
    }
}

/// Options for the matrix-free Cauchy contour integral (partial fraction)
/// phi-function evaluator ([`OperatorCauchyExpm`]).
///
/// Evaluates $\sum_j \varphi_{k_j}(h A) v_j$ by solving one complex shifted
/// linear system $(h A - \theta_i I) x_i = b_i$ per upper-half-plane pole
/// $\theta_i$ using complex GMRES, restarted GMRES, or BiCGSTAB.
///
/// Complex right preconditioners can be provided either by implementing
/// [`crate::ode_sys::OdeSys::fprecond_complex`] (recommended for ODE/PDE
/// systems) or by attaching an evaluator-level [`ComplexPrecondBuilder`] here
/// via [`Self::with_precond_builder`] or [`Self::with_precond_fn`].
///
/// Options are validated when the integrator is built; see
/// [`ExponentialIntegratorBuilder::build`].
#[derive(Clone)]
pub struct CauchyOptions {
    contour: CauchyContour,
    solver_options: CauchySolverOptions,
    precond_builder: Option<Arc<dyn ComplexPrecondBuilder<f64>>>,
}

impl fmt::Debug for CauchyOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CauchyOptions")
            .field("contour", &self.contour)
            .field("solver_options", &self.solver_options)
            .field("has_precond_builder", &self.precond_builder.is_some())
            .finish()
    }
}

impl Default for CauchyOptions {
    fn default() -> Self {
        Self {
            contour: CauchyContour::default(),
            solver_options: CauchySolverOptions::default(),
            precond_builder: None,
        }
    }
}

impl CauchyOptions {
    /// Set the contour (pole/weight family). Default: [`CauchyContour::Cram16`].
    pub fn with_contour(mut self, contour: CauchyContour) -> Self {
        self.contour = contour;
        self
    }

    /// Set the full iterative complex linear solver options.
    pub fn with_solver_options(mut self, solver_options: CauchySolverOptions) -> Self {
        self.solver_options = solver_options;
        self
    }

    /// Set the iterative complex linear solver algorithm.
    ///
    /// Default: [`CauchyLinearSolver::Gmres`].
    pub fn with_solver(mut self, solver: CauchyLinearSolver) -> Self {
        self.solver_options.solver = solver;
        self
    }

    /// Set the relative residual tolerance for the complex pole solves.
    ///
    /// Default: `1e-12`.
    pub fn with_rtol(mut self, rtol: f64) -> Self {
        self.solver_options.rtol = rtol;
        self
    }

    /// Set the absolute residual tolerance for the complex pole solves.
    ///
    /// Default: `0.0`.
    pub fn with_atol(mut self, atol: f64) -> Self {
        self.solver_options.atol = atol;
        self
    }

    /// Set the maximum iterations per pole solve (used by `Gmres` and `BiCgStab`).
    ///
    /// Default: `500`.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.solver_options.max_iters = max_iters;
        self
    }

    /// Set the `faer` parallelism inside each individual pole solve.
    ///
    /// Default: `Par::Seq`.
    pub fn with_solve_par(mut self, solve_par: Par) -> Self {
        self.solver_options.solve_par = solve_par;
        self
    }

    /// Enable or disable rayon parallelism across poles.
    ///
    /// Default: `true`.
    pub fn with_pole_parallel(mut self, pole_parallel: bool) -> Self {
        self.solver_options.pole_parallel = pole_parallel;
        self
    }

    /// Attach an evaluator-level [`ComplexPrecondBuilder`] used whenever
    /// [`crate::ode_sys::OdeSys::fprecond_complex`] does not supply
    /// preconditioners.
    pub fn with_precond_builder<B>(mut self, builder: B) -> Self
    where
        B: ComplexPrecondBuilder<f64> + 'static,
    {
        self.precond_builder = Some(Arc::new(builder));
        self
    }

    /// Attach a shared `Arc<dyn ComplexPrecondBuilder<f64>>`.
    pub fn with_shared_precond_builder(
        mut self,
        builder: Arc<dyn ComplexPrecondBuilder<f64>>,
    ) -> Self {
        self.precond_builder = Some(builder);
        self
    }

    /// Attach a per-pole complex preconditioner factory closure.
    pub fn with_precond_fn<F>(mut self, factory: F) -> Self
    where
        F: Fn(
                &dyn LinOp<f64>,
                Option<MatRef<'_, f64>>,
                f64,
                c64,
            ) -> Result<Option<ComplexPrecond<f64>>, StepError>
            + Send
            + Sync
            + 'static,
    {
        self.precond_builder = Some(matexp_operator_cauchy::fn_precond_builder(factory));
        self
    }

    /// Validate the Cauchy contour and solver options.
    fn validate(&self) -> Result<(), IntegratorBuildError> {
        self.solver_options
            .validate()
            .map_err(IntegratorBuildError::new)?;
        if let CauchyContour::Parabolic(order) = self.contour {
            if order < 2 || order % 2 != 0 {
                return Err(IntegratorBuildError::new(
                    "Cauchy parabolic contour order must be a positive even integer",
                ));
            }
        }
        Ok(())
    }

    /// Validate the options and construct the [`OperatorCauchyExpm`] evaluator.
    fn evaluator(&self) -> Result<OperatorCauchyExpm<f64>, IntegratorBuildError> {
        self.validate()?;
        let mut eval = match self.contour {
            CauchyContour::Cram8 => {
                matexp_operator_cauchy::gen_cram_operator_expm(8, self.solver_options)
            }
            CauchyContour::Cram12 => {
                matexp_operator_cauchy::gen_cram_operator_expm(12, self.solver_options)
            }
            CauchyContour::Cram16 => {
                matexp_operator_cauchy::gen_cram_operator_expm(16, self.solver_options)
            }
            CauchyContour::Parabolic(order) => {
                matexp_operator_cauchy::gen_parabolic_operator_expm(order, self.solver_options)
            }
        };
        if let Some(builder) = &self.precond_builder {
            eval.set_precond_builder(Some(Arc::clone(builder)));
        }
        Ok(eval)
    }
}

/// Choice of phi-function vector product evaluator for exponential integrators.
///
/// Default: `Krylov` with default [`KrylovOptions`].
#[derive(Clone, Debug)]
pub enum ExponentialEvaluator {
    /// Krylov subspace (Arnoldi) approximation.
    Krylov(KrylovOptions),
    /// Leja point polynomial interpolation.
    Leja(LejaOptions),
    /// Truncated Taylor series.
    Taylor(TaylorOptions),
    /// Contour integral (Cauchy / partial fraction) rational approximation.
    Cauchy(CauchyOptions),
}

impl Default for ExponentialEvaluator {
    fn default() -> Self {
        Self::Krylov(KrylovOptions::default())
    }
}

/// Builder for exponential time integrators.
///
/// Holds the initial condition, method, nonautonomous correction threshold and
/// phi-function evaluator choice. Construct the integrator with
/// [`ExponentialIntegratorBuilder::build`]. Default evaluator: Krylov with
/// default options; default `tol_fdt`: `1e-8`.
pub struct ExponentialIntegratorBuilder {
    t0: f64,
    y0: Mat<f64>,
    method: ExponentialMethod,
    tol_fdt: f64,
    evaluator: ExponentialEvaluator,
}

impl ExponentialIntegratorBuilder {
    /// Create a builder for an exponential integrator with default options.
    ///
    /// # Arguments
    ///
    /// * `t0` - initial time
    /// * `y0` - initial state, an $n \times 1$ column; it is copied
    /// * `method` - the exponential integration method
    pub fn new(t0: f64, y0: MatRef<'_, f64>, method: ExponentialMethod) -> Self {
        Self {
            t0,
            y0: y0.to_owned(),
            method,
            tol_fdt: 1e-8,
            evaluator: ExponentialEvaluator::default(),
        }
    }

    /// Set the threshold for the nonautonomous time derivative correction.
    ///
    /// The time derivative of the right hand side is estimated by a forward
    /// finite difference. A negative value disables the correction. For
    /// `Epi2`, `Exprb2` and `Epi3` any value $\ge 0$ enables the correction;
    /// for `Exprb3` the correction is used only when the max-norm of the
    /// estimated derivative exceeds `tol_fdt`. Default: `1e-8`. Valid range:
    /// any finite value, checked by [`ExponentialIntegratorBuilder::build`].
    ///
    /// # Arguments
    ///
    /// * `tol_fdt` - threshold for the nonautonomous correction; negative to disable
    pub fn with_tol_fdt(mut self, tol_fdt: f64) -> Self {
        self.tol_fdt = tol_fdt;
        self
    }

    /// Set the phi-function evaluator.
    ///
    /// Default: `ExponentialEvaluator::Krylov` with default options.
    ///
    /// # Arguments
    ///
    /// * `evaluator` - evaluator choice and its options
    pub fn with_evaluator(mut self, evaluator: ExponentialEvaluator) -> Self {
        self.evaluator = evaluator;
        self
    }

    /// Use the Krylov evaluator with the given options.
    ///
    /// # Arguments
    ///
    /// * `options` - Krylov evaluator options
    pub fn with_krylov(self, options: KrylovOptions) -> Self {
        self.with_evaluator(ExponentialEvaluator::Krylov(options))
    }

    /// Use the Leja evaluator with the given options.
    ///
    /// # Arguments
    ///
    /// * `options` - Leja evaluator options
    pub fn with_leja(self, options: LejaOptions) -> Self {
        self.with_evaluator(ExponentialEvaluator::Leja(options))
    }

    /// Use the Taylor evaluator with the given options.
    ///
    /// # Arguments
    ///
    /// * `options` - Taylor evaluator options
    pub fn with_taylor(self, options: TaylorOptions) -> Self {
        self.with_evaluator(ExponentialEvaluator::Taylor(options))
    }

    /// Use the matrix-free Cauchy contour integral evaluator with the given options.
    ///
    /// # Arguments
    ///
    /// * `options` - Cauchy evaluator options
    pub fn with_cauchy(self, options: CauchyOptions) -> Self {
        self.with_evaluator(ExponentialEvaluator::Cauchy(options))
    }

    /// Validate the configuration and construct the integrator.
    ///
    /// # Returns
    ///
    /// A boxed [`crate::ode_exprb::ExprbIntegrator`] for `Exprb3`, or a boxed
    /// [`crate::ode_epirk::EpirkIntegrator`] for `Epi2`, `Exprb2` and `Epi3`,
    /// using the selected evaluator.
    ///
    /// # Errors
    ///
    /// Returns an [`IntegratorBuildError`] if
    ///
    /// * `tol_fdt` is not finite, or
    /// * for a Krylov evaluator: `tol` is not finite and positive, `max_dim`
    ///   is 0, `m` is 0, `m` is greater than `max_dim`, or `iom` is 0, or
    /// * for a Leja evaluator: `tol` is not finite and positive, `m` is 0,
    ///   `m + 2` overflows, the spectrum bounds `a`, `b`, `c` are not finite,
    ///   `a > b` or `c < 0`, or (adaptive spectrum) `spec_tol` is not finite
    ///   and non-negative or `safety_factor` is not finite and positive, or
    /// * for a Taylor evaluator: `tol` is not finite and positive, `m` is 0,
    ///   or the bounds `a`, `b`, `c` are not finite, `a > b` or `c < 0`, or
    /// * for a Cauchy evaluator: tolerances are invalid, an iteration limit is
    ///   zero, or a parabolic contour order is zero or odd.
    pub fn build(&self) -> Result<BuiltIntegrator, IntegratorBuildError> {
        if !self.tol_fdt.is_finite() {
            return Err(IntegratorBuildError::new("tol_fdt must be finite"));
        }
        match &self.evaluator {
            ExponentialEvaluator::Krylov(options) => {
                options.validate()?;
                self.build_with(options.evaluator())
            }
            ExponentialEvaluator::Leja(options) => self.build_with(options.evaluator()?),
            ExponentialEvaluator::Taylor(options) => self.build_with(options.evaluator()?),
            ExponentialEvaluator::Cauchy(options) => self.build_with(options.evaluator()?),
        }
    }

    /// Construct the integrator around an already constructed evaluator.
    fn build_with<T>(&self, evaluator: T) -> Result<BuiltIntegrator, IntegratorBuildError>
    where
        T: LinOpPhikvEvaluator + 'static,
    {
        let method = self.method.name().to_string();
        let solver: BuiltIntegrator = match self.method {
            ExponentialMethod::Exprb3 => Box::new(
                ExprbIntegrator::new(self.t0, self.y0.as_ref(), method, evaluator)
                    .with_opt(String::from("tol_fdt"), self.tol_fdt),
            ),
            ExponentialMethod::Epi2
            | ExponentialMethod::Exprb2
            | ExponentialMethod::Epi3 => Box::new(
                EpirkIntegrator::new(self.t0, self.y0.as_ref(), method, evaluator)
                    .with_opt(String::from("tol_fdt"), self.tol_fdt),
            ),
        };
        Ok(solver)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_common::TestLvSys;

    #[test]
    fn builds_each_method_and_evaluator() {
        let y0 = faer::mat![[1.0_f64], [2.0_f64]];
        let sys = TestLvSys::new();
        let methods = [
            ExponentialMethod::Epi2,
            ExponentialMethod::Exprb2,
            ExponentialMethod::Epi3,
            ExponentialMethod::Exprb3,
        ];

        for method in methods {
            let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), method)
                .with_krylov(KrylovOptions::default().with_m(6).with_max_dim(20))
                .build()
                .unwrap();
            let step = solver.step(&sys, 0.01).unwrap();
            solver.accept_step(step);
            assert_eq!(solver.time(), 0.01);
        }

        for evaluator in [
            ExponentialEvaluator::Krylov(
                KrylovOptions::default().with_m(6).with_max_dim(20),
            ),
            ExponentialEvaluator::Krylov(
                KrylovOptions::default()
                    .with_dense_method(DenseExpmMethod::Cram8)
                    .with_m(6)
                    .with_max_dim(20),
            ),
            ExponentialEvaluator::Krylov(
                KrylovOptions::default()
                    .with_dense_method(DenseExpmMethod::Cram12)
                    .with_m(6)
                    .with_max_dim(20),
            ),
            ExponentialEvaluator::Leja(
                LejaOptions::default().with_m(6).with_spectrum(LejaSpectrum::static_bounds(
                    -10.0, 0.0, 0.0,
                )),
            ),
            ExponentialEvaluator::Taylor(TaylorOptions::default().with_m(6)),
            ExponentialEvaluator::Cauchy(CauchyOptions::default()),
            ExponentialEvaluator::Cauchy(
                CauchyOptions::default().with_contour(CauchyContour::Cram8),
            ),
            ExponentialEvaluator::Cauchy(
                CauchyOptions::default().with_contour(CauchyContour::Cram12),
            ),
            ExponentialEvaluator::Cauchy(
                CauchyOptions::default().with_contour(CauchyContour::Parabolic(24)),
            ),
        ] {
            ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
                .with_evaluator(evaluator)
                .build()
                .unwrap();
        }

        // Step every exponential method with the Cauchy builder helper (CRAM-16, CRAM-12, CRAM-8)
        for contour in [
            CauchyContour::Cram16,
            CauchyContour::Cram12,
            CauchyContour::Cram8,
        ] {
            for method in methods {
                let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), method)
                    .with_cauchy(CauchyOptions::default().with_contour(contour).with_rtol(1e-10))
                    .build()
                    .unwrap();
                let step = solver.step(&sys, 0.01).unwrap();
                solver.accept_step(step);
                assert_eq!(solver.time(), 0.01);
            }
        }
    }

    #[test]
    fn rejects_invalid_options() {
        let y0 = faer::mat![[1.0_f64]];
        assert!(ExponentialIntegratorBuilder::new(
            0.0,
            y0.as_ref(),
            ExponentialMethod::Epi2,
        )
        .with_krylov(KrylovOptions::default().with_m(21).with_max_dim(20))
        .build()
        .is_err());
        // iom must be at least 1
        assert!(ExponentialIntegratorBuilder::new(
            0.0,
            y0.as_ref(),
            ExponentialMethod::Epi2,
        )
        .with_krylov(KrylovOptions::default().with_iom(0))
        .build()
        .is_err());
        // Cauchy rejects odd/zero parabolic order, zero max_iters, and bad tolerances
        for bad_cauchy in [
            CauchyOptions::default().with_contour(CauchyContour::Parabolic(0)),
            CauchyOptions::default().with_contour(CauchyContour::Parabolic(15)),
            CauchyOptions::default().with_max_iters(0),
            CauchyOptions::default().with_rtol(0.0).with_atol(0.0),
            CauchyOptions::default().with_solver(CauchyLinearSolver::RestartedGmres {
                max_iter_inner: 0,
                max_iter_outer: 10,
            }),
        ] {
            assert!(
                ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
                    .with_cauchy(bad_cauchy)
                    .build()
                    .is_err()
            );
        }
    }

    #[test]
    fn krylov_max_substeps_is_plumbed_to_evaluator() {
        assert_eq!(KrylovOptions::default().evaluator().max_substeps(), 0);
        let options = KrylovOptions::default().with_max_substeps(3);
        assert_eq!(options.evaluator().max_substeps(), 3);
    }

    #[test]
    fn krylov_max_substeps_matches_unsubstepped() {
        let y0 = faer::mat![[1.0_f64], [2.0_f64]];
        let sys = TestLvSys::new();
        // Exprb3 is left out: its last stage uses the fixed dimension
        // `apply_phi_k`, whose substepped form runs on the extended operator
        // and so needs a larger (n + k) Krylov dimension than the state size.
        for method in [ExponentialMethod::Epi2, ExponentialMethod::Exprb2] {
            let step_with = |max_substeps: usize| {
                let options = KrylovOptions::default()
                    .with_m(10)
                    .with_max_dim(20)
                    .with_iom(20)
                    .with_tol(1e-12)
                    .with_max_substeps(max_substeps);
                let mut solver = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), method)
                    .with_krylov(options)
                    .build()
                    .unwrap();
                solver.step(&sys, 0.1).unwrap().y
            };
            let base = step_with(0);
            for max_substeps in [2, 4] {
                let sub = step_with(max_substeps);
                assert!(
                    (&sub - &base).norm_max() < 1e-9,
                    "{method:?} N={max_substeps}"
                );
            }
        }
    }

    #[test]
    fn parses_exponential_and_evaluator_names() {
        assert_eq!(ExponentialMethod::from_str("exprb3"), Ok(ExponentialMethod::Exprb3));
        assert_eq!(DenseExpmMethod::from_str("cram"), Ok(DenseExpmMethod::Cram16));
        assert_eq!(DenseExpmMethod::from_str("cram_8"), Ok(DenseExpmMethod::Cram8));
        assert_eq!(DenseExpmMethod::from_str("cram_12"), Ok(DenseExpmMethod::Cram12));
        assert_eq!(DenseExpmMethod::from_str("cram_16"), Ok(DenseExpmMethod::Cram16));
        assert_eq!(LejaDdMethod::from_str("dd_taylor"), Ok(LejaDdMethod::Taylor));
        assert_eq!(CauchyContour::from_str("cram"), Ok(CauchyContour::Cram16));
        assert_eq!(CauchyContour::from_str("cram_8"), Ok(CauchyContour::Cram8));
        assert_eq!(CauchyContour::from_str("cram_12"), Ok(CauchyContour::Cram12));
        assert_eq!(CauchyContour::from_str("cram_16"), Ok(CauchyContour::Cram16));
        assert_eq!(
            CauchyContour::from_str("parabolic"),
            Ok(CauchyContour::Parabolic(24))
        );
        assert!(CauchyContour::from_str("unknown").is_err());
    }

    #[test]
    fn cauchy_builder_fallback_preconditioner_works_without_odesys_hook() {
        use crate::matexp_operator_cauchy::ProbedDiagonalPrecondBuilder;
        use crate::ode_sys::OdeSys;

        struct DiagonalOnlySys {
            rates: Col<f64>,
        }

        impl<'a> OdeSys<'a> for DiagonalOnlySys {
            fn frhs(&self, _t: f64, x: MatRef<'_, f64>) -> Mat<f64> {
                Mat::from_fn(x.nrows(), 1, |i, _| -self.rates[i] * x[(i, 0)])
            }
            fn fjac(&'a self, _t: f64, _x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + 'a> {
                Box::new(self.rates.map(|r| -*r).into_diagonal())
            }
        }

        let sys = DiagonalOnlySys {
            rates: faer::col![1.0, 1.0e4, 1.0e6],
        };
        let y0 = faer::mat![[1.0_f64], [2.0], [3.0]];
        let dt = 0.1;

        // Without preconditioning, 1 GMRES iteration fails cleanly as StepError
        let mut unpre = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
            .with_cauchy(CauchyOptions::default().with_max_iters(1))
            .build()
            .unwrap();
        assert!(unpre.step(&sys, dt).is_err());

        // With CauchyOptions::with_precond_builder fallback, 1 GMRES iteration succeeds
        let mut pre = ExponentialIntegratorBuilder::new(0.0, y0.as_ref(), ExponentialMethod::Epi2)
            .with_cauchy(
                CauchyOptions::default()
                    .with_max_iters(1)
                    .with_precond_builder(ProbedDiagonalPrecondBuilder::new()),
            )
            .build()
            .unwrap();
        let step = pre.step(&sys, dt).unwrap();
        for i in 0..3 {
            let exact = (-dt * sys.rates[i]).exp() * y0[(i, 0)];
            assert!((step.y[(i, 0)] - exact).abs() < 1e-10);
        }
    }
}
