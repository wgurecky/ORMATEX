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
//! Builder for implicit (BDF and DIRK/SDIRK) time integrators.
//!
//! Provides [`ImplicitMethod`], the supported implicit schemes, and
//! [`ImplicitIntegratorBuilder`], which validates Newton-Krylov solver
//! options and constructs a boxed [`crate::ode_implicit::BdfIntegrator`] or
//! [`crate::ode_implicit::DirkIntegrator`]. Implicit stage equations are solved
//! with a Newton-Krylov iteration, so these methods are suited to stiff
//! problems.
//!
//! # References
//!
//! * Hairer, E., Wanner, G. Solving Ordinary Differential Equations II: Stiff
//!   and Differential-Algebraic Problems. Springer, 1996.
//! * Alexander, R. Diagonally implicit Runge-Kutta methods for stiff ODEs.
//!   SIAM J. Numer. Anal. 14(6) (1977) 1006-1021.
use std::str::FromStr;

use faer::prelude::*;

use crate::integrator_builder::{BuiltImplicitIntegrator, IntegratorBuildError};
use crate::linear_solver::{LinearSolver, PreconditionerProvider};
use crate::newton::NewtonOptions;
use crate::ode_implicit::{BdfIntegrator, DirkIntegrator};
use crate::tableau_implicit::ImplicitBT;

/// Implicit methods available from [`ImplicitIntegratorBuilder`].
///
/// The BDF variants are linear multistep methods; the remaining variants are
/// diagonally implicit Runge-Kutta (DIRK) methods defined by a Butcher tableau
/// from [`crate::tableau_implicit::ImplicitBT`]. Orders and stage counts
/// follow the tableau documentation. The name accepted by `FromStr` (case
/// insensitive) is given for each variant.
///
/// # References
///
/// * Hairer, E., Wanner, G. Solving Ordinary Differential Equations II: Stiff
///   and Differential-Algebraic Problems. Springer, 1996.
/// * Alexander, R. Diagonally implicit Runge-Kutta methods for stiff ODEs.
///   SIAM J. Numer. Anal. 14(6) (1977) 1006-1021.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImplicitMethod {
    /// Backward (implicit) Euler. BDF family, order 1, 1 implicit stage.
    /// Names: `bdf1`, `backeuler`, `implicit_euler`.
    Bdf1,
    /// Two-step backward differentiation formula. BDF family, order 2. The
    /// first step, when only one past state is available, is taken with
    /// backward Euler. Name: `bdf2`.
    Bdf2,
    /// Crank-Nicolson (trapezoidal rule). ESDIRK family, order 2, 2 stages
    /// (the first stage is explicit). Name: `cn`.
    CrankNicolson,
    /// Two-stage SDIRK, $\gamma = 1 - 1/\sqrt{2}$. SDIRK family, order 2,
    /// 2 stages. Name: `sdirk22`.
    Sdirk22,
    /// Three-stage SDIRK with $\gamma = 1/4$. SDIRK family, order 2,
    /// 3 stages. Name: `sdirk32`.
    Sdirk32,
    /// Three-stage SDIRK Norsett variant with $\gamma = (3 - \sqrt{3})/6$.
    /// SDIRK family, order 2, 3 stages. Name: `sdirk32_norsett`.
    Sdirk32Norsett,
    /// Three-stage, third order SDIRK of Alexander (1977) with
    /// $\gamma \approx 0.4358665$. SDIRK family, order 3, 3 stages.
    /// Name: `sdirk33`.
    Sdirk33,
}

impl FromStr for ImplicitMethod {
    type Err = IntegratorBuildError;

    fn from_str(method: &str) -> Result<Self, Self::Err> {
        match method.to_ascii_lowercase().as_str() {
            "bdf1" | "backeuler" | "implicit_euler" => Ok(Self::Bdf1),
            "bdf2" => Ok(Self::Bdf2),
            "cn" => Ok(Self::CrankNicolson),
            "sdirk22" => Ok(Self::Sdirk22),
            "sdirk32" => Ok(Self::Sdirk32),
            "sdirk32_norsett" => Ok(Self::Sdirk32Norsett),
            "sdirk33" => Ok(Self::Sdirk33),
            _ => Err(IntegratorBuildError::new(format!(
                "unsupported implicit time integration method: {method}"
            ))),
        }
    }
}

/// Builder for implicit (BDF and DIRK/SDIRK) integrators.
///
/// Holds the initial condition, method choice, and Newton-Krylov solver
/// options. By default the solver is unpreconditioned GMRES. Use
/// [`Self::with_precond`] and [`Self::with_lin_solver`] in either order.
/// The backend and provider can borrow discretization data for `'a`; `y0` is copied.
///
/// ```
/// use ormatex::integrator_builder::{ImplicitIntegratorBuilder, ImplicitMethod};
/// use ormatex::linear_solver::{BicgstabSolver, FixedPrecond};
/// use ormatex::ode_sys::OdeSys;
/// use faer::prelude::*;
///
/// struct Decay;
/// impl OdeSys for Decay {
///     fn frhs(&self, _: f64, x: MatRef<f64>) -> Mat<f64> {
///         faer::mat![[-x[(0, 0)]], [-4.0 * x[(1, 0)]]]
///     }
/// }
/// let y0 = faer::mat![[1.0], [1.0]];
/// // Inverse diagonal of I - dt * J for backward Euler with dt = 0.25.
/// let inverse = faer::col![0.8, 0.5].into_diagonal();
/// let mut solver = ImplicitIntegratorBuilder::new(0.0, y0.as_ref(), ImplicitMethod::Bdf1)
///     .with_lin_solver(BicgstabSolver::default())
///     .with_precond(FixedPrecond(&inverse))
///     .build().unwrap();
/// let step = solver.step(&Decay, 0.25).unwrap();
/// assert!((step.y[(1, 0)] - 0.5).abs() < 1e-8);
/// solver.accept_step(step);
/// // Remove the provider, keeping BiCGSTAB and the accepted state.
/// solver.set_precond(None).unwrap();
/// solver.solver_stats().print();
/// assert_eq!(solver.time(), 0.25);
/// ```
pub struct ImplicitIntegratorBuilder<'a> {
    t0: f64,
    y0: Mat<f64>,
    method: ImplicitMethod,
    newton_options: NewtonOptions,
    precond: Option<Box<dyn PreconditionerProvider + 'a>>,
    linear_solver: Option<Box<dyn LinearSolver<'a> + 'a>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::newton::BacktrackingOptions;
    use crate::ode_sys::OdeSys;
    use faer::matrix_free::LinOp;

    #[test]
    fn parses_implicit_aliases() {
        assert_eq!(
            ImplicitMethod::from_str("backeuler"),
            Ok(ImplicitMethod::Bdf1)
        );
        assert_eq!(
            ImplicitMethod::from_str("implicit_euler"),
            Ok(ImplicitMethod::Bdf1)
        );
        assert_eq!(
            ImplicitMethod::from_str("CN"),
            Ok(ImplicitMethod::CrankNicolson)
        );
    }

    // With y0 = 9 and dt = 1 the first BDF stage residual is sqrt(y) - 1.
    struct DampedEulerSys;

    impl OdeSys for DampedEulerSys {
        fn frhs(&self, _t: f64, x: MatRef<'_, f64>) -> Mat<f64> {
            let y = x[(0, 0)];
            faer::mat![[2.0 * (y - 9.0) - (y.sqrt() - 1.0)]]
        }

        fn fjac(&self, _t: f64, x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + '_> {
            Box::new(faer::mat![[2.0 - 0.5 / x[(0, 0)].sqrt()]])
        }

        fn fmass(&self, _t: f64) -> Option<Box<dyn LinOp<f64> + '_>> {
            Some(Box::new(faer::mat![[2.0]]))
        }
    }

    #[test]
    fn configures_backtracking_for_bdf2_bootstrap() {
        let y0 = faer::mat![[9.0]];
        let builder = || ImplicitIntegratorBuilder::new(0.0, y0.as_ref(), ImplicitMethod::Bdf2);
        let mut full_steps = builder().build().unwrap();
        assert!(full_steps.step(&DampedEulerSys, 1.0).is_err());
        assert_eq!(full_steps.time(), 0.0);
        assert_eq!(full_steps.state(), y0);

        let mut damped = builder()
            .with_newton_options(NewtonOptions {
                line_search: Some(BacktrackingOptions::default()),
                ..NewtonOptions::default()
            })
            .build()
            .unwrap();
        let step = damped.step(&DampedEulerSys, 1.0).unwrap();
        assert!((step.y[(0, 0)] - 1.0).abs() < 3e-8);
    }
}

impl<'a> ImplicitIntegratorBuilder<'a> {
    /// Create a builder for an implicit integrator with default [`NewtonOptions`].
    ///
    /// # Arguments
    ///
    /// * `t0` - initial time
    /// * `y0` - initial state, an $n \times 1$ column; it is copied
    /// * `method` - the implicit method to use
    pub fn new(t0: f64, y0: MatRef<'_, f64>, method: ImplicitMethod) -> Self {
        Self {
            t0,
            y0: y0.to_owned(),
            method,
            newton_options: NewtonOptions::default(),
            precond: None,
            linear_solver: None,
        }
    }

    /// Set the Newton-Krylov tolerances, iteration limits and optional line search.
    /// The options are validated by [`Self::build`].
    pub fn with_newton_options(mut self, options: NewtonOptions) -> Self {
        self.newton_options = options;
        self
    }

    /// Install a right preconditioner on the selected backend at build time.
    /// Overrides a provider configured directly on the backend.
    pub fn with_precond(mut self, provider: impl PreconditionerProvider + 'a) -> Self {
        self.precond = Some(Box::new(provider));
        self
    }

    /// Supply a solver for both Newton corrections and mass solves, e.g.
    /// [`crate::linear_solver::BicgstabSolver`].
    pub fn with_lin_solver(mut self, solver: impl LinearSolver<'a> + 'a) -> Self {
        self.linear_solver = Some(Box::new(solver));
        self
    }

    /// Construct the integrator.
    ///
    /// # Returns
    ///
    /// A [`BuiltImplicitIntegrator`] with runtime access to `set_lin_solver`
    /// and `set_precond`. It can be coerced to [`crate::integrator_builder::BuiltIntegrator`]
    /// when only the common stepping interface is needed.
    ///
    /// # Errors
    ///
    /// Returns an [`IntegratorBuildError`] for invalid Newton options or if
    /// the selected backend rejects the requested preconditioner.
    pub fn build(self) -> Result<BuiltImplicitIntegrator<'a>, IntegratorBuildError> {
        self.newton_options
            .validate()
            .map_err(IntegratorBuildError::new)?;
        let bdf = |order| {
            Box::new(BdfIntegrator::new(
                self.t0,
                self.y0.as_ref(),
                order,
                self.newton_options,
            ))
        };
        let dirk = |bt| {
            Box::new(DirkIntegrator::new(
                self.t0,
                self.y0.as_ref(),
                bt,
                self.newton_options,
            ))
        };
        let mut integrator: BuiltImplicitIntegrator<'a> = match self.method {
            ImplicitMethod::Bdf1 => bdf(1),
            ImplicitMethod::Bdf2 => bdf(2),
            ImplicitMethod::CrankNicolson => dirk(ImplicitBT::crank_nicolson()),
            ImplicitMethod::Sdirk22 => dirk(ImplicitBT::sdirk22()),
            ImplicitMethod::Sdirk32 => dirk(ImplicitBT::sdirk32()),
            ImplicitMethod::Sdirk32Norsett => dirk(ImplicitBT::sdirk32_norsett()),
            ImplicitMethod::Sdirk33 => dirk(ImplicitBT::sdirk33()),
        };
        if let Some(solver) = self.linear_solver {
            integrator.set_lin_solver(solver);
        }
        if let Some(provider) = self.precond {
            integrator
                .set_precond(Some(provider))
                .map_err(|err| IntegratorBuildError::new(err.msg))?;
        }
        Ok(integrator)
    }
}
