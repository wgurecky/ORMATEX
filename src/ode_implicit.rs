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

//! Implicit time integrators.
//!
//! Provides implicit integrators for $y^\prime  = f(t, y)$ that solve a nonlinear system
//! in each step with Newton iteration (matrix-free GMRES by default; see [`crate::newton`]):
//!
//! * [`DirkIntegrator`] - generic DIRK / SDIRK / ESDIRK methods defined by an
//!   [`ImplicitBT`] Butcher tableau (implicit Euler, Crank-Nicolson, SDIRK).
//! * [`BdfIntegrator`] - the BDF1 (backward Euler) and BDF2 linear multistep
//!   methods with constant step size.
//!
//! Both integrators implement [`crate::ode_traits::IntegrateSys`], use fixed step
//! sizes and provide no embedded error estimate.
//! Use [`IntegrateImplicitSys`] or [`crate::integrator_builder::ImplicitIntegratorBuilder`]
//! to select the linear solver for Newton corrections and explicit-stage mass solves.
//!
//! # Mass matrices
//!
//! An [`OdeSys`] may supply a mass matrix $M$ through [`OdeSys::fmass`], which
//! describes the problem $M y^\prime = f(t, y)$. Both integrators support this,
//! including a singular $M$ (index one differential-algebraic systems) in the
//! cases noted below. Without a mass matrix ($M = I$) the arithmetic is the
//! same as for a plain ODE.
//!
//! For a DIRK method the stage derivatives are $k_i = M^{-1} f(t_i, Y_i)$ and
//! $Y_i = y_n + \Delta t \sum_j a_{ij} k_j$. Each implicit stage solves
//!
//! $$ G(Y_i) = M (Y_i - Y_{expl}) - \Delta t \thinspace a_{ii} f(t_i, Y_i) = 0 $$
//!
//! with Newton's method, where $Y_{expl} = y_n + \Delta t \sum_{j<i} a_{ij} k_j$.
//! The Newton matrix is exactly the Jacobian of $G$,
//!
//! $$ W = M - \Delta t \thinspace a_{ii} J, $$
//!
//! which is provided by [`ShiftedLinOp`] with $\gamma = 1$ and
//! $s = -\Delta t \thinspace a_{ii}$. The stage derivative of an implicit stage is
//! recovered as $k_i = (Y_i - Y_{expl}) / (\Delta t \thinspace a_{ii})$, so no solve with
//! $M$ is needed. BDF2 solves
//! $M (y - \frac{4}{3} y_n + \frac{1}{3} y_{n-1}) - \frac{2}{3} \Delta t \thinspace f(t_{n+1}, y) = 0$
//! with $W = M - \frac{2}{3} \Delta t J$, and BDF1 is the implicit Euler DIRK method.
//!
//! Notes and limitations:
//!
//! * An explicit stage ($a_{ii} = 0$, for example the first stage of
//!   Crank-Nicolson) needs $k = M^{-1} f$, which uses the linear backend (with
//!   the linear tolerances and iteration limit of the integrator). Such methods
//!   therefore require a nonsingular $M$. BDF1, BDF2 and the SDIRK methods have
//!   only implicit stages and work with singular $M$.
//! * For a time dependent $M(t)$, $M$ is evaluated at the stage time $t_i$
//!   (at $t_{n+1}$ for BDF2). This is an approximation, exact for a constant $M$.
//! * For a differential-algebraic system the initial state should satisfy the
//!   algebraic constraints. Order reduction may occur for the algebraic
//!   components.
//!
//! # References
//!
//! * Alexander, R., "Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s",
//!   SIAM J. Numer. Anal. 14(6) (1977) 1006-1021
//! * Hairer, E. and Wanner, G., "Solving Ordinary Differential Equations II:
//!   Stiff and Differential-Algebraic Problems", 2nd ed., Springer Series in
//!   Computational Mathematics 14, Springer, 1996
use crate::linear_solver::{LinearSolveKind, LinearSolver, LinearSystem, PreconditionerProvider};
use crate::newton::{NewtonOptions, NewtonSolver};
use crate::ode_sys::*;
use crate::ode_traits::IntegrateSys;
pub use crate::solver_stats::ImplicitSolverStats;
use crate::tableau_implicit::ImplicitBT;
use faer::matrix_free::LinOp;
use faer::prelude::*;
use std::collections::VecDeque;

/// Linear solver configuration for DIRK and BDF, including steppers returned
/// by [`crate::integrator_builder::ImplicitIntegratorBuilder::build`].
/// `'a` is the lifetime of borrowed solver data, e.g. a discretization. Changes
/// preserve accepted state, BDF history and statistics. Call `reset_ic` when
/// switching problems and replace any provider tied to the old discretization.
pub trait IntegrateImplicitSys<'a>: IntegrateSys {
    /// Access the solver shared by all stages and time steps.
    fn newton_solver(&mut self) -> &mut NewtonSolver<'a>;

    /// Snapshot of work since construction or the last statistics reset.
    fn solver_stats(&self) -> ImplicitSolverStats;

    /// Replace the current linear solver and its caches.
    fn set_lin_solver(&mut self, solver: Box<dyn LinearSolver<'a> + 'a>) {
        self.newton_solver().set_lin_solver(solver);
    }

    /// Replace or remove the preconditioner on the current backend. Returns
    /// an error if the backend does not support external preconditioning.
    fn set_precond(
        &mut self,
        provider: Option<Box<dyn PreconditionerProvider + 'a>>,
    ) -> Result<(), StepError> {
        self.newton_solver().set_precond(provider)
    }

    /// Select a linear solver, including any backend-specific preconditioning.
    fn with_lin_solver(mut self, solver: impl LinearSolver<'a> + 'a) -> Self
    where
        Self: Sized,
    {
        self.set_lin_solver(Box::new(solver));
        self
    }

    /// Configure the selected backend. On concrete steppers select the solver first.
    fn with_precond(mut self, provider: impl PreconditionerProvider + 'a) -> Result<Self, StepError>
    where
        Self: Sized,
    {
        self.set_precond(Some(Box::new(provider)))?;
        Ok(self)
    }
}

/// DIRK and BDF both solve `M (y - base) - dt_a f(t, y) = 0`.
fn solve_stage(
    newton: &mut NewtonSolver<'_>,
    sys: &dyn OdeSys,
    t: f64,
    base: MatRef<'_, f64>,
    guess: MatRef<'_, f64>,
    dt_a: f64,
    mass: Option<&dyn LinOp<f64>>,
) -> Result<Mat<f64>, StepError> {
    newton.solve(
        t,
        guess,
        |t, y| {
            let dy = y - base;
            let m_dy = match mass {
                Some(m) => apply_linop(m, dy.as_ref()),
                None => dy,
            };
            m_dy - Scale(dt_a) * sys.frhs(t, y)
        },
        |t, y| ShiftedLinOp::new(sys.fjac(t, y), mass, Shift::implicit(dt_a)),
    )
}

/// Advance `y' = f(t,y)` by one step `dt` using the implicit Butcher tableau `bt`.
///
/// For each stage `i`:
///
/// 1. Build the explicit accumulation
///    `y_expl = y0 + dt * \sum_{j < i} a[i][j] * k[j]`
///
/// 2. Explicit stage. (`a[i][i] == 0`):
///    `k[i] = f(t + c[i]*dt, y_expl)`
///
/// 3. Implicit stage. (`a[i][i] != 0`):
///    Solve  `g(y_i) = y_i - y_expl - dt*a[i][i]*f(t_i, y_i) = 0`
///    using Newton-Krylov, starting from `y_expl`, with Jacobian
///    `I - dt*a[i][i]*J_f`.
///    Then `k[i] = f(t_i, y_i)`.
///
/// Finally `y_{n+1} = y0 + dt * \sum_i b[i] * k[i]`.
///
/// # Mass matrix
///
/// With a mass matrix $M$ (`OdeSys::fmass`) the implicit stage solves
/// $M (y_i - y_{expl}) - \Delta t \thinspace a_{ii} f(t_i, y_i) = 0$ with Newton matrix
/// $M - \Delta t \thinspace a_{ii} J$, and the stage derivative is
/// `k[i] = (y_i - y_expl) / (dt*a_ii)`. Explicit stages use `k[i] = M^{-1} f`
/// computed with the same linear backend. See the module documentation.
fn dirk_step(
    sys: &dyn OdeSys,
    t: f64,
    y0: MatRef<'_, f64>,
    dt: f64,
    bt: &ImplicitBT,
    newton: &mut NewtonSolver<'_>,
) -> Result<StepResult<f64, Mat<f64>>, StepError> {
    let s = bt.s;
    // Stage derivatives k[i] = f(t + c[i]*dt, y_i)
    let mut k: Vec<Mat<f64>> = Vec::with_capacity(s);

    for i in 0..s {
        // explicit accumulation: y_expl = y0 + dt * \sum_{j<i} a[i][j]*k[j]
        let mut y_expl: Mat<f64> = y0.to_owned();
        for j in 0..i {
            y_expl = y_expl.as_ref() + faer::Scale(dt * bt.a[i][j]) * k[j].as_ref();
        }

        let a_ii = bt.a[i][i];
        let t_i = t + bt.c[i] * dt;

        // Optional mass matrix M(t_i). `None` means M = I.
        let mass = sys.fmass(t_i);

        let k_i: Mat<f64> = if a_ii == 0.0 {
            // Explicit stage: k_i = M^{-1} f(t_i, y_expl)
            let f_i = sys.frhs(t_i, y_expl.as_ref());
            match &mass {
                None => f_i,
                Some(m) => {
                    let lin_sys = LinearSystem {
                        w_op: m.as_ref(),
                        t: t_i,
                        x: y_expl.as_ref(),
                        shift: Shift::MASS,
                        kind: LinearSolveKind::Mass,
                    };
                    let mut derivative = Mat::zeros(f_i.nrows(), 1);
                    newton
                        .solve_linear(lin_sys, f_i.as_ref(), derivative.as_mut())
                        .map_err(|mut err| {
                            err.msg = format!("mass matrix solve failed: {err}");
                            err
                        })?;
                    derivative
                }
            }
        } else {
            log::debug!("Implicit stage: {}", i + 1);
            // Implicit stage
            // Solve  g(y_i) = M (y_i - y_expl) - dt*a_ii*f(t_i, y_i) = 0
            // dg/dy_i = M - dt*a_ii * J_f(t_i, y_i)
            let y_i = solve_stage(
                newton,
                sys,
                t_i,
                y_expl.as_ref(),
                y_expl.as_ref(),
                dt * a_ii,
                mass.as_deref(),
            )?;
            // Stage derivative k_i = M^{-1} f(t_i, y_i). With a mass matrix this is
            // obtained from the stage equation without solving with M:
            // k_i = (y_i - y_expl) / (dt*a_ii)
            match &mass {
                None => sys.frhs(t_i, y_i.as_ref()),
                Some(_) => faer::Scale(1.0 / (dt * a_ii)) * (y_i.as_ref() - y_expl.as_ref()),
            }
        };

        k.push(k_i);
    }

    // final accumulation: y_{n+1} = y0 + dt * \sum_i ( b[i]*k[i] )
    let mut y_new: Mat<f64> = y0.to_owned();
    for i in 0..s {
        y_new = y_new.as_ref() + faer::Scale(dt * bt.b[i]) * k[i].as_ref();
    }
    Ok(StepResult::new(t + dt, dt, y_new, None))
}

/// Generic single-step DIRK / SDIRK integrator defined by an [`ImplicitBT`] tableau.
///
/// Works with any fully-implicit or ESDIRK tableau: Backward Euler,
/// Crank-Nicolson, SDIRK22, SDIRK32, SDIRK32 (Norsett), SDIRK33, etc.
///
/// Each implicit stage is solved by Newton-Krylov with the supplied [`NewtonOptions`].
///
/// Systems with a mass matrix (`OdeSys::fmass`), $M y^\prime = f$, are supported.
/// Tableaux with an explicit stage (such as Crank-Nicolson) require a nonsingular
/// $M$. See the module documentation.
pub struct DirkIntegrator<'a> {
    bt: ImplicitBT,
    t: f64,
    y: Mat<f64>,
    newton: NewtonSolver<'a>,
}

impl<'a> DirkIntegrator<'a> {
    /// Set the initial conditions and create a DIRK integrator.
    ///
    /// # Arguments
    ///
    /// * `t0` - initial time
    /// * `y0` - initial state
    /// * `bt` - Butcher tableau of the method, for example
    ///   [`ImplicitBT::sdirk32`]
    /// * `newton_options` - Newton-Krylov solver options for the stage equations
    ///
    /// # Panics
    ///
    /// Panics if the Newton options are invalid.
    pub fn new(
        t0: f64,
        y0: MatRef<'_, f64>,
        bt: ImplicitBT,
        newton_options: NewtonOptions,
    ) -> Self {
        newton_options.validate().expect("invalid Newton options");
        Self {
            bt,
            t: t0,
            y: y0.to_owned(),
            newton: NewtonSolver::new(newton_options),
        }
    }
}

impl<'a> IntegrateImplicitSys<'a> for DirkIntegrator<'a> {
    fn solver_stats(&self) -> ImplicitSolverStats {
        self.newton.solver_stats()
    }
    fn newton_solver(&mut self) -> &mut NewtonSolver<'a> {
        &mut self.newton
    }
}

impl IntegrateSys for DirkIntegrator<'_> {
    type TimeType = f64;
    type SysStateType = Mat<f64>;

    fn print_solver_stats(&self) {
        self.newton.solver_stats().print();
    }

    fn reset_solver_stats(&mut self) {
        self.newton.reset_solver_stats();
    }

    fn step(
        &mut self,
        sys: &dyn OdeSys,
        dt: Self::TimeType,
    ) -> Result<StepResult<Self::TimeType, Self::SysStateType>, StepError> {
        let clock = std::time::Instant::now();
        let res = dirk_step(sys, self.t, self.y.as_ref(), dt, &self.bt, &mut self.newton);
        self.newton.stats.step_attempts += 1;
        self.newton.stats.failed_steps += usize::from(res.is_err());
        self.newton.stats.step_time += clock.elapsed();
        res
    }

    fn time(&self) -> Self::TimeType {
        self.t
    }

    fn state(&self) -> Self::SysStateType {
        self.y.clone()
    }

    fn accept_step(&mut self, s: StepResult<Self::TimeType, Self::SysStateType>) {
        self.newton.stats.accepted_steps += 1;
        self.t = s.t;
        self.y = s.y;
    }

    fn reset_ic(&mut self, t0: Self::TimeType, y0: Self::SysStateType) {
        self.newton.reset();
        self.t = t0;
        self.y = y0;
    }
}

/// BDF linear multistep integrator.
///
/// `order = 1` - BDF1 (Backward Euler); delegates to `dirk_step` with
///               `ImplicitBT::implicit_euler()`.
///
/// `order = 2` - BDF2; requires solution history. Bootstraps with BDF1 on the
///               first step when history is not yet full.  Cannot be expressed
///               as a Butcher tableau (multistep method).
///
/// BDF2 assumes a constant step size and uses
///
/// $$ y_{n+1} = \frac{4}{3} y_n - \frac{1}{3} y_{n-1} + \frac{2}{3} \Delta t \thinspace f(t_{n+1}, y_{n+1}) $$
///
/// Each step is solved by Newton-Krylov with the supplied [`NewtonOptions`].
///
/// Systems with a mass matrix (`OdeSys::fmass`), $M y^\prime = f$, are supported,
/// including a singular $M$. The BDF2 Newton matrix is
/// $M - \frac{2}{3} \Delta t \thinspace J$. See the module documentation.
pub struct BdfIntegrator<'a> {
    order: usize,
    t: f64,
    /// History: index 0 = y_n (most recent), index 1 = y_{n-1}
    y_hist: VecDeque<Mat<f64>>,
    newton: NewtonSolver<'a>,
}

impl<'a> BdfIntegrator<'a> {
    /// Set the initial conditions and create a BDF integrator.
    ///
    /// # Arguments
    ///
    /// * `t0` - initial time
    /// * `y0` - initial state
    /// * `order` - order of the method, 1 (BDF1) or 2 (BDF2)
    /// * `newton_options` - Newton-Krylov solver options for each time step
    ///
    /// # Panics
    ///
    /// Panics if the Newton options are invalid. An unsupported `order` is
    /// not detected here, but causes a panic when stepping.
    pub fn new(t0: f64, y0: MatRef<'_, f64>, order: usize, newton_options: NewtonOptions) -> Self {
        newton_options.validate().expect("invalid Newton options");
        let mut y_hist = VecDeque::with_capacity(order);
        y_hist.push_front(y0.to_owned());
        Self {
            order,
            t: t0,
            y_hist,
            newton: NewtonSolver::new(newton_options),
        }
    }

    /// BDF1 delegates to ImplicitBT::implicit_euler()
    fn step_order_1(
        &mut self,
        sys: &dyn OdeSys,
        dt: f64,
    ) -> Result<StepResult<f64, Mat<f64>>, StepError> {
        dirk_step(
            sys,
            self.t,
            self.y_hist[0].as_ref(),
            dt,
            &ImplicitBT::implicit_euler(),
            &mut self.newton,
        )
    }

    /// BDF2: linear multistep
    fn step_order_2(
        &mut self,
        sys: &dyn OdeSys,
        dt: f64,
    ) -> Result<StepResult<f64, Mat<f64>>, StepError> {
        let t = self.t;
        let y0 = self.y_hist[0].as_ref(); // y_n
        let y1 = self.y_hist[1].as_ref(); // y_{n-1}

        // BDF2 formula:
        //   M (y_{n+1} - (4/3)*y_n + (1/3)*y_{n-1}) = (2/3)*dt*f(t+dt, y_{n+1})
        // (M = I when the system has no mass matrix).
        let base = Scale(4.0 / 3.0) * y0 - Scale(1.0 / 3.0) * y1;
        let mass = sys.fmass(t + dt);
        let y_new = solve_stage(
            &mut self.newton,
            sys,
            t + dt,
            base.as_ref(),
            y0,
            (2.0 / 3.0) * dt,
            mass.as_deref(),
        )?;
        Ok(StepResult::new(t + dt, dt, y_new, None))
    }
}

impl<'a> IntegrateImplicitSys<'a> for BdfIntegrator<'a> {
    fn solver_stats(&self) -> ImplicitSolverStats {
        self.newton.solver_stats()
    }
    fn newton_solver(&mut self) -> &mut NewtonSolver<'a> {
        &mut self.newton
    }
}

impl IntegrateSys for BdfIntegrator<'_> {
    type TimeType = f64;
    type SysStateType = Mat<f64>;

    fn print_solver_stats(&self) {
        self.newton.solver_stats().print();
    }

    fn reset_solver_stats(&mut self) {
        self.newton.reset_solver_stats();
    }

    fn step(
        &mut self,
        sys: &dyn OdeSys,
        dt: Self::TimeType,
    ) -> Result<StepResult<Self::TimeType, Self::SysStateType>, StepError> {
        let clock = std::time::Instant::now();
        let res = match self.order {
            1 => self.step_order_1(sys, dt),
            2 => {
                if self.y_hist.len() >= 2 {
                    self.step_order_2(sys, dt)
                } else {
                    // Bootstrap: not enough history yet, use BDF1
                    self.step_order_1(sys, dt)
                }
            }
            _ => panic!("BdfIntegrator: unsupported order {}", self.order),
        };
        self.newton.stats.step_attempts += 1;
        self.newton.stats.failed_steps += usize::from(res.is_err());
        self.newton.stats.step_time += clock.elapsed();
        res
    }

    fn time(&self) -> Self::TimeType {
        self.t
    }

    fn state(&self) -> Self::SysStateType {
        self.y_hist[0].to_owned()
    }

    fn accept_step(&mut self, s: StepResult<Self::TimeType, Self::SysStateType>) {
        self.newton.stats.accepted_steps += 1;
        self.t = s.t;
        self.y_hist.push_front(s.y);
        if self.y_hist.len() > self.order {
            self.y_hist.pop_back();
        }
    }

    fn reset_ic(&mut self, t0: Self::TimeType, y0: Self::SysStateType) {
        self.newton.reset();
        self.y_hist.clear();
        self.y_hist.push_front(y0);
        self.t = t0;
    }
}

#[cfg(test)]
mod test_implicit {
    use super::*;
    use crate::integrator_builder::{ImplicitIntegratorBuilder, ImplicitMethod};
    use crate::linear_solver::{
        BicgstabSolver, GmresSolver, LinearSolveStats, LinearSolverOptions,
    };
    use crate::newton::BacktrackingOptions;
    use crate::ode_rk::RkIntegrator;
    use crate::test_common::*;
    use faer::matrix_free::Precond;
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    /// Test parameters: Lotka-Volterra y0=[5,4], 10 steps * dt=0.01, tf=0.1
    const DT: f64 = 0.01;
    const N_STEPS: usize = 10;
    const T_END: f64 = DT * N_STEPS as f64; // 0.1 s

    fn tight_newton_options() -> NewtonOptions {
        NewtonOptions {
            residual_atol: 1e-12,
            linear: LinearSolverOptions {
                rtol: 1e-12,
                ..Default::default()
            },
            ..NewtonOptions::default()
        }
    }

    #[derive(Debug, PartialEq)]
    struct PreconditionerRequest {
        time: f64,
        state: [f64; 2],
        shift: Shift,
        kind: LinearSolveKind,
    }

    struct DiagonalMassSys;

    #[derive(Default)]
    struct DiagonalProvider {
        requests: Rc<RefCell<Vec<PreconditionerRequest>>>,
        inverse: Option<faer::diag::Diag<f64>>,
        builds: Rc<Cell<usize>>,
        previous_shift: Option<Shift>,
    }

    impl OdeSys for DiagonalMassSys {
        fn frhs(&self, _t: f64, x: MatRef<'_, f64>) -> Mat<f64> {
            faer::mat![[-2.0 * x[(0, 0)]], [-32.0 * x[(1, 0)]]]
        }

        fn fjac(&self, _t: f64, _x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + '_> {
            Box::new(faer::col![-2.0, -32.0].into_diagonal())
        }

        fn fmass(&self, _t: f64) -> Option<Box<dyn LinOp<f64> + '_>> {
            Some(Box::new(faer::col![2.0, 8.0].into_diagonal()))
        }
    }

    impl PreconditionerProvider for DiagonalProvider {
        fn prepare(
            &mut self,
            lin_sys: LinearSystem<'_>,
        ) -> Result<Option<&dyn Precond<f64>>, StepError> {
            let LinearSystem {
                t, x, shift, kind, ..
            } = lin_sys;
            self.requests.borrow_mut().push(PreconditionerRequest {
                time: t,
                state: [x[(0, 0)], x[(1, 0)]],
                shift,
                kind,
            });
            if self.previous_shift != Some(shift) {
                self.builds.set(self.builds.get() + 1);
                let inverse = faer::col![
                    (2.0 * shift.mass - 2.0 * shift.jacobian).recip(),
                    (8.0 * shift.mass - 32.0 * shift.jacobian).recip(),
                ];
                self.inverse = Some(inverse.into_diagonal());
                self.previous_shift = Some(shift);
            }
            Ok(self.inverse.as_ref().map(|p| p as &dyn Precond<f64>))
        }
        fn reset(&mut self) {
            self.previous_shift = None;
        }
    }

    #[test]
    fn runtime_preconditioner_replacement_preserves_bdf_history() {
        let y0 = faer::mat![[1.0], [1.0]];
        let options = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut solver = ImplicitIntegratorBuilder::new(0.0, y0.as_ref(), ImplicitMethod::Bdf2)
            .with_newton_options(options)
            .with_lin_solver(GmresSolver::default().with_precond(DiagonalProvider::default()))
            .build()
            .unwrap();
        let first = solver.step(&DiagonalMassSys, 0.25).unwrap();
        solver.accept_step(first);
        solver.set_precond(None).unwrap();
        assert!(solver.step(&DiagonalMassSys, 0.25).is_err());
        solver
            .set_precond(Some(Box::new(DiagonalProvider::default())))
            .unwrap();
        let second = solver.step(&DiagonalMassSys, 0.25).unwrap();
        assert_eq!(second.t, 0.5);
        assert!((second.y[(0, 0)] - 22.0 / 35.0).abs() < 1e-12);
    }

    #[test]
    fn providers_are_independent_and_reuse_factors_until_reset_or_shift_change() {
        let sys = DiagonalMassSys;
        let y0 = faer::mat![[1.0], [1.0]];
        for method in [ImplicitMethod::Bdf1, ImplicitMethod::Sdirk22] {
            let make_solver = || {
                let pc = DiagonalProvider::default();
                let builds = pc.builds.clone();
                let solver = ImplicitIntegratorBuilder::new(0.0, y0.as_ref(), method)
                    .with_precond(pc)
                    .build()
                    .unwrap();
                (solver, builds)
            };
            let (mut a, a_builds) = make_solver();
            let (mut b, b_builds) = make_solver();
            run_steps(a.as_mut(), &sys, 0.25, 2);
            assert_eq!((a_builds.get(), b_builds.get()), (1, 0));
            // Discard one proposal and retry at a different step size.
            a.step(&sys, 0.25).unwrap();
            a.step(&sys, 0.125).unwrap();
            assert_eq!(a.time(), 0.5);
            assert_eq!(a_builds.get(), 2);
            a.reset_ic(0.0, y0.clone());
            let restarted = a.step(&sys, 0.125).unwrap();
            let fresh = b.step(&sys, 0.125).unwrap();
            assert_eq!(restarted.y, fresh.y);
            assert_eq!((a_builds.get(), b_builds.get()), (3, 1));
        }
    }

    #[test]
    fn custom_solver_handles_mass_and_newton_and_propagates_failure() {
        struct DiagonalSolve(Rc<RefCell<Vec<LinearSolveKind>>>);
        impl LinearSolver<'_> for DiagonalSolve {
            fn solve(
                &mut self,
                lin_sys: LinearSystem<'_>,
                rhs: MatRef<'_, f64>,
                mut out: MatMut<'_, f64>,
                options: &LinearSolverOptions,
            ) -> Result<LinearSolveStats, StepError> {
                assert_eq!(options.max_iters, 1);
                assert_eq!(out.norm_max(), 0.0);
                self.0.borrow_mut().push(lin_sys.kind);
                if self.0.borrow().len() == 3 {
                    return Err(StepError {
                        error_code: 77,
                        msg: "factorization failed".into(),
                    });
                }
                // For a diagonal operator, W * ones gives its diagonal.
                let diagonal = apply_linop(lin_sys.w_op, Mat::ones(2, 1).as_ref());
                for i in 0..2 {
                    out[(i, 0)] = rhs[(i, 0)] / diagonal[(i, 0)];
                }
                let residual_norm = (rhs - apply_linop(lin_sys.w_op, out.as_ref())).norm_l2();
                Ok(LinearSolveStats {
                    iterations: 1,
                    operator_products: 2,
                    residual_norm,
                })
            }
        }
        let x0 = faer::mat![[1.0], [1.0]];
        let calls = Rc::new(RefCell::new(Vec::new()));
        let mut solver =
            ImplicitIntegratorBuilder::new(0.0, x0.as_ref(), ImplicitMethod::CrankNicolson)
                .with_lin_solver(DiagonalSolve(calls.clone()))
                .with_newton_options(NewtonOptions {
                    linear: LinearSolverOptions {
                        max_iters: 1,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .build()
                .unwrap();
        let first = solver.step(&DiagonalMassSys, 0.25).unwrap();
        assert!((first.y[(0, 0)] - 7.0 / 9.0).abs() < 1e-12);
        assert!((first.y[(1, 0)] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(
            *calls.borrow(),
            [
                LinearSolveKind::Mass,
                LinearSolveKind::Newton { iteration: 1 }
            ]
        );
        solver.accept_step(first);
        let err = solver.step(&DiagonalMassSys, 0.25).err().unwrap();
        assert_eq!(err.error_code, 77);
        assert!(err.msg.contains("mass matrix solve failed"));
        assert_eq!(solver.time(), 0.25);

        // Replace the failed backend on the built DIRK stepper and retry.
        let retry_calls = Rc::new(RefCell::new(Vec::new()));
        solver.set_lin_solver(Box::new(DiagonalSolve(retry_calls.clone())));
        let second = solver.step(&DiagonalMassSys, 0.25).unwrap();
        assert_eq!(retry_calls.borrow().len(), 2);
        assert_eq!(calls.borrow().len(), 3);
        assert_eq!(second.t, 0.5);
        assert!((second.y[(0, 0)] - 49.0 / 81.0).abs() < 1e-12);
        assert!((second.y[(1, 0)] - 1.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn bicgstab_preconditions_mass_and_newton_solves_and_resets_provider() {
        let y0 = faer::mat![[1.0], [1.0]];
        let options = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            max_iters: 1,
            ..Default::default()
        };
        let mut solver =
            ImplicitIntegratorBuilder::new(0.0, y0.as_ref(), ImplicitMethod::CrankNicolson)
                .with_newton_options(options)
                .with_lin_solver(BicgstabSolver::default())
                .build()
                .unwrap();
        let err = solver.step(&DiagonalMassSys, 0.25).err().unwrap();
        assert!(err.msg.contains("mass matrix solve failed: BiCGSTAB"));

        let provider = DiagonalProvider::default();
        let requests = provider.requests.clone();
        let builds = provider.builds.clone();
        solver.set_precond(Some(Box::new(provider))).unwrap();
        let step = solver.step(&DiagonalMassSys, 0.25).unwrap();
        assert!((step.y[(0, 0)] - 7.0 / 9.0).abs() < 1e-12);
        assert!((step.y[(1, 0)] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(requests.borrow().len(), 2);
        assert_eq!(requests.borrow()[0].kind, LinearSolveKind::Mass);
        assert_eq!(
            requests.borrow()[1].kind,
            LinearSolveKind::Newton { iteration: 1 }
        );
        assert_eq!(builds.get(), 2);

        let stats = solver.solver_stats();
        assert_eq!(
            (
                stats.step_attempts,
                stats.accepted_steps,
                stats.failed_steps
            ),
            (2, 0, 1)
        );
        assert_eq!(
            (
                stats.linear_solves,
                stats.mass_solves,
                stats.linear_failures
            ),
            (3, 2, 1)
        );
        assert_eq!((stats.nonlinear_solves, stats.newton_iterations), (1, 1));
        assert_eq!(stats.preconditioner_requests, 2);
        assert_eq!(stats.linear_iterations, 2);
        // Both successful solves converge after the first BiCGSTAB half-step.
        assert_eq!(stats.operator_products, 4);
        assert!(stats.step_time >= stats.linear_solve_time);

        // With zero initial data only the explicit mass solve runs. Repeating
        // it after reset must rebuild even though its shift is unchanged.
        for count in [3, 4] {
            solver.reset_ic(0.0, Mat::zeros(2, 1));
            let step = solver.step(&DiagonalMassSys, 0.25).unwrap();
            assert_eq!(step.y.norm_max(), 0.0);
            assert_eq!(builds.get(), count);
        }
    }

    #[test]
    fn dirk_preconditions_explicit_mass_and_implicit_stage_solves() {
        let sys = DiagonalMassSys;
        let provider = DiagonalProvider::default();
        let requests = provider.requests.clone();
        let x0 = faer::mat![[1.0], [1.0]];
        let options = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            max_iters: 1,
            ..NewtonOptions::default()
        };
        let mut solver =
            ImplicitIntegratorBuilder::new(2.0, x0.as_ref(), ImplicitMethod::CrankNicolson)
                .with_newton_options(options)
                .with_precond(provider)
                .build()
                .unwrap();
        let step = solver.step(&sys, 0.25).unwrap();
        assert!((step.y[(0, 0)] - 7.0 / 9.0).abs() < 1e-12);
        assert!((step.y[(1, 0)] - 1.0 / 3.0).abs() < 1e-12);

        let requests = requests.borrow();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0],
            PreconditionerRequest {
                time: 2.0,
                state: [1.0, 1.0],
                shift: Shift::MASS,
                kind: LinearSolveKind::Mass,
            }
        );
        assert_eq!(requests[1].time, 2.25);
        assert_eq!(requests[1].shift, Shift::implicit(0.125));
        assert_eq!(requests[1].kind, LinearSolveKind::Newton { iteration: 1 });
        assert!((requests[1].state[0] - 0.875).abs() < 1e-12);
        assert!((requests[1].state[1] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn bdf2_preconditions_bootstrap_and_multistep_solves() {
        let sys = DiagonalMassSys;
        let provider = DiagonalProvider::default();
        let requests = provider.requests.clone();
        let x0 = faer::mat![[1.0], [1.0]];
        let options = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            max_iters: 1,
            ..NewtonOptions::default()
        };
        let dt = 0.25;
        let mut solver = BdfIntegrator::new(2.0, x0.as_ref(), 2, options)
            .with_precond(provider)
            .unwrap();
        let first = solver.step(&sys, dt).unwrap();
        assert!((first.y[(0, 0)] - 0.8).abs() < 1e-12);
        assert!((first.y[(1, 0)] - 0.5).abs() < 1e-12);
        let first_state = [first.y[(0, 0)], first.y[(1, 0)]];
        solver.accept_step(first);
        let second = solver.step(&sys, dt).unwrap();
        assert!((second.y[(0, 0)] - 22.0 / 35.0).abs() < 1e-12);
        assert!((second.y[(1, 0)] - 0.2).abs() < 1e-12);
        assert_eq!(
            *requests.borrow(),
            [
                PreconditionerRequest {
                    time: 2.25,
                    state: [1.0, 1.0],
                    shift: Shift::implicit(dt),
                    kind: LinearSolveKind::Newton { iteration: 1 },
                },
                PreconditionerRequest {
                    time: 2.5,
                    state: first_state,
                    shift: Shift::implicit((2.0 / 3.0) * dt),
                    kind: LinearSolveKind::Newton { iteration: 1 },
                },
            ]
        );
    }

    #[test]
    fn ode_newton_requests_preconditioner_for_its_operator() {
        let sys = DiagonalMassSys;
        let provider = DiagonalProvider::default();
        let requests = provider.requests.clone();
        let x0 = faer::mat![[1.0], [1.0]];
        let options = NewtonOptions {
            linear: LinearSolverOptions {
                max_iters: 1,
                ..Default::default()
            },
            max_iters: 1,
            ..NewtonOptions::default()
        };
        let solution = NewtonSolver::new(options)
            .with_lin_solver(GmresSolver::default().with_precond(provider))
            .solve_sys(&sys, 2.0, x0.as_ref(), Shift::JACOBIAN)
            .unwrap();
        assert!(solution.norm_l2() < 1e-12);
        assert_eq!(
            *requests.borrow(),
            [PreconditionerRequest {
                time: 2.0,
                state: [1.0, 1.0],
                shift: Shift::JACOBIAN,
                kind: LinearSolveKind::Newton { iteration: 1 },
            }]
        );
    }

    fn run_steps(
        solver: &mut dyn IntegrateSys<TimeType = f64, SysStateType = Mat<f64>>,
        sys: &dyn OdeSys,
        dt: f64,
        n: usize,
    ) {
        for _ in 0..n {
            let res = solver.step(sys, dt).unwrap();
            solver.accept_step(res);
        }
    }

    /// Generate the RK4 reference solution on Lotka-Volterra at t = T_END.
    ///
    /// RK4 is 4th order; global error at t=0.1 with dt=0.01 is
    /// O(dt^4) ~= 1e-8, negligible compared with the 1st-3rd order implicit
    /// errors being tested.
    fn rk4_reference() -> Mat<f64> {
        let sys = TestLvSys::new();
        let y0 = faer::mat![[5.0_f64,], [4.0_f64,]];
        let mut rk4 = RkIntegrator::new(0.0, y0.as_ref(), 4);
        for _ in 0..N_STEPS {
            let res = rk4.step(&sys, DT).unwrap();
            rk4.accept_step(res);
        }
        println!("RK4 reference at t={T_END}: y = {:?}", rk4.state());
        rk4.state()
    }

    /// Assert `y` is within `tol_rel` (relative) of the RK4 reference `y_ref`.
    ///
    /// Scale is max(|y_ref[i]|, 1e-8) to handle near-zero components.
    fn assert_close_to_rk4(label: &str, y: &Mat<f64>, y_ref: &Mat<f64>, tol_rel: f64) {
        for row in 0..y_ref.nrows() {
            let diff = (y[(row, 0)] - y_ref[(row, 0)]).abs();
            let scale = y_ref[(row, 0)].abs().max(1e-8);
            let tol = tol_rel * scale;
            assert!(
                diff < tol,
                "{label} component[{row}]: got {:.8}, RK4={:.8}, \
                 rel-err={:.2e} exceeds tol {tol_rel:.2e}",
                y[(row, 0)],
                y_ref[(row, 0)],
                diff / scale
            );
        }
    }

    /// BDF1 with finite-difference Jacobian (JFNK path) vs RK4 baseline.
    /// BDF1 is 1st order; 5 % relative tolerance at dt=0.01.
    #[test]
    fn test_bdf1_jfnk() {
        let y_rk4 = rk4_reference();
        let sys = TestLvFdSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = BdfIntegrator::new(0.0, y0.as_ref(), 1, tight_newton_options());
        for _ in 0..N_STEPS {
            let res = solver.step(&sys, DT).unwrap();
            solver.accept_step(res);
        }
        let y = solver.state();
        println!("BDF1 JFNK at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("BDF1 JFNK", &y, &y_rk4, 5e-2);
    }

    /// BDF2 with exact analytic Jacobian vs RK4 baseline.
    /// BDF2 is 2nd order; 0.5 % relative tolerance at dt=0.01.
    #[test]
    fn test_bdf2_nk() {
        let y_rk4 = rk4_reference();
        let sys = TestLvSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = BdfIntegrator::new(0.0, y0.as_ref(), 2, tight_newton_options());
        for _ in 0..N_STEPS {
            let res = solver.step(&sys, DT).unwrap();
            solver.accept_step(res);
        }
        let y = solver.state();
        println!("BDF2 NK at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("BDF2 NK", &y, &y_rk4, 5e-3);
    }

    /// SDIRK22 with finite-difference Jacobian (JFNK) vs RK4.
    /// 2nd order; 0.5 % relative tolerance at dt=0.01.
    #[test]
    fn test_sdirk22_fd() {
        let y_rk4 = rk4_reference();
        let sys = TestLvFdSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = DirkIntegrator::new(
            0.0,
            y0.as_ref(),
            ImplicitBT::sdirk22(),
            tight_newton_options(),
        );
        run_steps(&mut solver, &sys, DT, N_STEPS);
        let y = solver.state();
        println!("SDIRK22 FD at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("SDIRK22 FD", &y, &y_rk4, 5e-3);
    }

    /// SDIRK22 with exact analytic Jacobian vs RK4.
    #[test]
    fn test_sdirk22_exact_jac() {
        let y_rk4 = rk4_reference();
        let sys = TestLvSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = DirkIntegrator::new(
            0.0,
            y0.as_ref(),
            ImplicitBT::sdirk22(),
            tight_newton_options(),
        );
        run_steps(&mut solver, &sys, DT, N_STEPS);
        let y = solver.state();
        println!("SDIRK22 exact Jac at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("SDIRK22 exact Jac", &y, &y_rk4, 5e-3);
    }

    /// SDIRK32 (L-stable, gamma=1/4) with finite-difference Jacobian vs RK4.
    /// 2nd order; 0.5 % relative tolerance at dt=0.01.
    #[test]
    fn test_sdirk32_fd() {
        let y_rk4 = rk4_reference();
        let sys = TestLvFdSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = DirkIntegrator::new(
            0.0,
            y0.as_ref(),
            ImplicitBT::sdirk32(),
            tight_newton_options(),
        );
        run_steps(&mut solver, &sys, DT, N_STEPS);
        let y = solver.state();
        println!("SDIRK32 FD at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("SDIRK32 FD", &y, &y_rk4, 5e-3);
    }

    /// SDIRK32 (L-stable default) with exact analytic Jacobian vs RK4.
    #[test]
    fn test_sdirk32_exact_jac() {
        let y_rk4 = rk4_reference();
        let sys = TestLvSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = DirkIntegrator::new(
            0.0,
            y0.as_ref(),
            ImplicitBT::sdirk32(),
            tight_newton_options(),
        );
        run_steps(&mut solver, &sys, DT, N_STEPS);
        let y = solver.state();
        println!("SDIRK32 exact Jac at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("SDIRK32 exact Jac", &y, &y_rk4, 5e-3);
    }

    /// SDIRK32 Norsett variant (gamma=(3-sqrt(3))/6) with exact analytic Jacobian vs RK4.
    #[test]
    fn test_sdirk32_norsett_exact_jac() {
        let y_rk4 = rk4_reference();
        let sys = TestLvSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = DirkIntegrator::new(
            0.0,
            y0.as_ref(),
            ImplicitBT::sdirk32_norsett(),
            tight_newton_options(),
        );
        run_steps(&mut solver, &sys, DT, N_STEPS);
        let y = solver.state();
        println!("SDIRK32 Norsett at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("SDIRK32 Norsett", &y, &y_rk4, 5e-3);
    }

    /// SDIRK33 Alexander (1977) - 3rd order - vs RK4.
    /// 3rd order; 0.05 % relative tolerance at dt=0.01 (tighter than 2nd order).
    #[test]
    fn test_sdirk33_exact_jac() {
        let y_rk4 = rk4_reference();
        let sys = TestLvSys::new();
        let y0 = faer::mat![[5.0,], [4.0,]];
        let mut solver = DirkIntegrator::new(
            0.0,
            y0.as_ref(),
            ImplicitBT::sdirk33(),
            tight_newton_options(),
        );
        run_steps(&mut solver, &sys, DT, N_STEPS);
        let y = solver.state();
        println!("SDIRK33 Alexander at t={T_END}: y = {:?}", y);
        assert_close_to_rk4("SDIRK33 Alexander", &y, &y_rk4, 5e-4);
    }

    /// All implicit DIRK variants are tested against the RK4 reference solution
    /// at t=0.1 (10 steps x dt=0.01) on the Lotka-Volterra system.
    ///
    /// Tolerance reflects the expected global error for each method's order:
    ///   order 1  (Backward Euler):  O(dt)    -> 5 %
    ///   order 2  (CN, SDIRK22/32):  O(dt^2)  -> 0.5 %
    ///   order 3  (SDIRK33):         O(dt^3)  -> 0.05 %
    ///
    /// RK4 global error is O(dt^4) ~= 1e-8 at t=0.1, negligible as reference.
    #[test]
    fn test_implicit_methods_vs_rk4() {
        let y_rk4 = rk4_reference();
        println!("RK4 reference at t={T_END}: {:?}", y_rk4);

        // (method name, ImplicitBT, expected order, relative tolerance)
        let methods: &[(&str, ImplicitBT, usize, f64)] = &[
            ("ImplicitEuler", ImplicitBT::implicit_euler(), 1, 5e-2),
            ("CrankNicolson", ImplicitBT::crank_nicolson(), 2, 5e-3),
            ("SDIRK22", ImplicitBT::sdirk22(), 2, 5e-3),
            ("SDIRK32", ImplicitBT::sdirk32(), 2, 5e-3),
            ("SDIRK32_Norsett", ImplicitBT::sdirk32_norsett(), 2, 5e-3),
            ("SDIRK33", ImplicitBT::sdirk33(), 3, 5e-4),
        ];

        for (name, bt, order, tol_rel) in methods {
            let sys = TestLvSys::new();
            let y0 = faer::mat![[5.0_f64,], [4.0_f64,]];
            let mut solver =
                DirkIntegrator::new(0.0, y0.as_ref(), bt.clone(), tight_newton_options());
            run_steps(&mut solver, &sys, DT, N_STEPS);
            let y = solver.state();

            // Compute relative error vs RK4 for reporting
            let rel_err: Vec<f64> = (0..y_rk4.nrows())
                .map(|r| {
                    let diff = (y[(r, 0)] - y_rk4[(r, 0)]).abs();
                    let scale = y_rk4[(r, 0)].abs().max(1e-8);
                    diff / scale
                })
                .collect();
            println!(
                "{name} (order {order}): y={:?}  rel-err={:?}  tol={tol_rel:.2e}",
                (0..y.nrows())
                    .map(|r| format!("{:.6}", y[(r, 0)]))
                    .collect::<Vec<_>>(),
                rel_err
                    .iter()
                    .map(|e| format!("{e:.2e}"))
                    .collect::<Vec<_>>()
            );

            assert_close_to_rk4(name, &y, &y_rk4, *tol_rel);
        }
    }

    // ---------------------------------------------------------------------
    // Mass matrix tests
    // ---------------------------------------------------------------------

    /// Lotka-Volterra with constant diagonal mass matrix: `M y' = f(y)`.
    struct MassLvSys {
        m: Mat<f64>,
    }

    impl OdeSys for MassLvSys {
        fn frhs(&self, t: f64, x: MatRef<f64>) -> Mat<f64> {
            crate::ode_utils::lv_sys_rhs(t, x)
        }
        fn fmass(&self, _t: f64) -> Option<Box<dyn LinOp<f64> + '_>> {
            Some(Box::new(self.m.clone()))
        }
    }

    /// The same problem with `M^{-1}` folded into the rhs: `y' = M^{-1} f(y)`, no mass matrix.
    struct ScaledLvSys {
        m_inv_diag: Vec<f64>,
    }

    impl OdeSys for ScaledLvSys {
        fn frhs(&self, t: f64, x: MatRef<f64>) -> Mat<f64> {
            let mut f = crate::ode_utils::lv_sys_rhs(t, x);
            for i in 0..f.nrows() {
                f[(i, 0)] *= self.m_inv_diag[i];
            }
            f
        }
    }

    /// Every implicit method must solve `M y' = f` to the same result as the
    /// equivalent system `y' = M^{-1} f` (including the explicit first stage of
    /// Crank-Nicolson, which needs a solve with `M`).
    #[test]
    fn test_mass_matrix_matches_scaled_system() {
        let mass_sys = MassLvSys {
            m: faer::mat![[2.0, 0.0], [0.0, 3.0]],
        };
        let scaled_sys = ScaledLvSys {
            m_inv_diag: vec![0.5, 1.0 / 3.0],
        };
        let y0 = faer::mat![[5.0_f64,], [4.0_f64,]];
        let options = NewtonOptions {
            line_search: Some(BacktrackingOptions::default()),
            ..tight_newton_options()
        };

        let mut integrators: Vec<(
            &str,
            Box<dyn Fn() -> Box<dyn IntegrateSys<TimeType = f64, SysStateType = Mat<f64>>>>,
        )> = Vec::new();
        for (name, order) in [("bdf1", 1), ("bdf2", 2)] {
            let y0 = y0.clone();
            integrators.push((
                name,
                Box::new(move || Box::new(BdfIntegrator::new(0.0, y0.as_ref(), order, options))),
            ));
        }
        for (name, bt) in [
            ("cn", ImplicitBT::crank_nicolson()),
            ("sdirk22", ImplicitBT::sdirk22()),
            ("sdirk32", ImplicitBT::sdirk32()),
            ("sdirk32_norsett", ImplicitBT::sdirk32_norsett()),
            ("sdirk33", ImplicitBT::sdirk33()),
        ] {
            let y0 = y0.clone();
            integrators.push((
                name,
                Box::new(move || {
                    Box::new(DirkIntegrator::new(0.0, y0.as_ref(), bt.clone(), options))
                }),
            ));
        }

        for (name, make) in integrators {
            let mut with_mass = make();
            let mut scaled = make();
            for _ in 0..N_STEPS {
                let r = with_mass.step(&mass_sys, DT).unwrap();
                with_mass.accept_step(r);
                let r = scaled.step(&scaled_sys, DT).unwrap();
                scaled.accept_step(r);
            }
            let diff = (with_mass.state() - scaled.state()).norm_max();
            println!("{name}: |y_mass - y_scaled|_max = {diff:.3e}");
            assert!(
                diff < 1e-7,
                "{name}: mass matrix result differs by {diff:.3e}"
            );
        }
    }

    /// Index-1 DAE `y1' = -y1`, `0 = y1 - y2` written as `M y' = A y` with the
    /// singular mass matrix `M = diag(1, 0)`. The algebraic constraint must hold
    /// after every step, and `y1` must decay as `exp(-t)`.
    struct DaeSys {
        a: Mat<f64>,
        m: Mat<f64>,
    }

    impl OdeSys for DaeSys {
        fn frhs(&self, _t: f64, x: MatRef<f64>) -> Mat<f64> {
            self.a.as_ref() * x
        }
        fn fjac(&self, _t: f64, _x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + '_> {
            Box::new(self.a.clone())
        }
        fn fmass(&self, _t: f64) -> Option<Box<dyn LinOp<f64> + '_>> {
            Some(Box::new(self.m.clone()))
        }
    }

    #[test]
    fn test_singular_mass_matrix_dae() {
        let sys = DaeSys {
            a: faer::mat![[-1.0, 0.0], [1.0, -1.0]],
            m: faer::mat![[1.0, 0.0], [0.0, 0.0]],
        };
        let y0 = faer::mat![[1.0_f64,], [1.0_f64,]];

        // (name, integrator). All stages are implicit so a singular M is allowed.
        let mut solvers: Vec<(
            &str,
            Box<dyn IntegrateSys<TimeType = f64, SysStateType = Mat<f64>>>,
        )> = vec![
            (
                "bdf1",
                Box::new(BdfIntegrator::new(
                    0.0,
                    y0.as_ref(),
                    1,
                    tight_newton_options(),
                )),
            ),
            (
                "bdf2",
                Box::new(BdfIntegrator::new(
                    0.0,
                    y0.as_ref(),
                    2,
                    tight_newton_options(),
                )),
            ),
            (
                "sdirk22",
                Box::new(DirkIntegrator::new(
                    0.0,
                    y0.as_ref(),
                    ImplicitBT::sdirk22(),
                    tight_newton_options(),
                )),
            ),
            (
                "sdirk32",
                Box::new(DirkIntegrator::new(
                    0.0,
                    y0.as_ref(),
                    ImplicitBT::sdirk32(),
                    tight_newton_options(),
                )),
            ),
            (
                "sdirk33",
                Box::new(DirkIntegrator::new(
                    0.0,
                    y0.as_ref(),
                    ImplicitBT::sdirk33(),
                    tight_newton_options(),
                )),
            ),
        ];
        for (name, solver) in solvers.iter_mut() {
            for _ in 0..N_STEPS {
                let r = solver.step(&sys, DT).unwrap();
                solver.accept_step(r);
            }
            let y = solver.state();
            let constraint = (y[(0, 0)] - y[(1, 0)]).abs();
            let err = (y[(0, 0)] - (-T_END).exp()).abs();
            println!("{name}: constraint = {constraint:.3e}, y1 err = {err:.3e}");
            assert!(
                constraint < 1e-8,
                "{name}: algebraic constraint violated: {constraint:.3e}"
            );
            assert!(err < 1e-3, "{name}: y1 error {err:.3e}");
        }
    }
}
