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
//! Test and example helpers: small ODE systems (quadratic, Lotka-Volterra, Bateman) and test matrices.
use crate::ode_sys::*;
use crate::ode_utils::{bateman_sys_jac, bateman_sys_rhs, lv_sys_jac, lv_sys_rhs};
use faer::matrix_free::LinOp;
use faer::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Test system with quadratic rhs $f(x) = x x - 1$, with zeros at $x = \pm 1$ (intended for 1x1 states).
pub struct TestQuadSys {
    _sys_x: Mat<f64>,
}
impl TestQuadSys {
    /// Create the system from a state matrix (stored but not used by the rhs).
    pub fn new(sys_x: Mat<f64>) -> Self {
        Self { _sys_x: sys_x }
    }
}
impl OdeSys for TestQuadSys {
    // define nonlin fn
    fn frhs(&self, _t: f64, x: MatRef<f64>) -> Mat<f64> {
        // x^2 - 1  has zeros a -1, 1
        x.as_ref() * x.as_ref() - faer::Mat::full(x.nrows(), x.ncols(), 1.0)
    }
}

/// Lotka-Volterra system ([`lv_sys_rhs`]) with a finite difference Jacobian.
pub struct TestLvFdSys;
impl TestLvFdSys {
    /// Create the Lotka-Volterra system.
    pub fn new() -> Self {
        Self
    }
}
impl OdeSys for TestLvFdSys {
    fn frhs(&self, t: f64, x: MatRef<f64>) -> Mat<f64> {
        lv_sys_rhs(t, x)
    }
}

/// Lotka-Volterra system ([`lv_sys_rhs`]) with the exact Jacobian [`lv_sys_jac`].
pub struct TestLvSys;
impl TestLvSys {
    /// Create the Lotka-Volterra system.
    pub fn new() -> Self {
        Self
    }
}
impl OdeSys for TestLvSys {
    fn frhs(&self, t: f64, x: MatRef<f64>) -> Mat<f64> {
        lv_sys_rhs(t, x)
    }
    fn fjac(&self, t: f64, x: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + '_> {
        Box::new(lv_sys_jac(t, x))
    }
}

/// Three-species Bateman system with a constant sparse Jacobian.
pub struct TestBatemanSys {
    /// Shared by the RHS, Jacobian products and any problem-specific preconditioner.
    pub jac: SparseColMat<usize, f64>,
}

impl TestBatemanSys {
    /// Assemble the five nonzero entries once.
    pub fn new() -> Self {
        Self { jac: bateman_sys_jac() }
    }
}

impl OdeSys for TestBatemanSys {
    fn frhs(&self, _: f64, x: MatRef<f64>) -> Mat<f64> {
        &self.jac * x
    }

    fn fjac(&self, _: f64, _: MatRef<'_, f64>) -> Box<dyn LinOp<f64> + '_> {
        Box::new(self.jac.as_ref())
    }
}

/// Linear Bateman-type system ([`bateman_sys_rhs`]) with a finite difference Jacobian.
pub struct TestBatemanFdSys;
impl TestBatemanFdSys {
    /// Create the Bateman system.
    pub fn new() -> Self {
        Self
    }
}
impl OdeSys for TestBatemanFdSys {
    fn frhs(&self, t: f64, x: MatRef<f64>) -> Mat<f64> {
        bateman_sys_rhs(t, x)
    }
}

/// Test $3 \times 3$ lower bidiagonal matrix with real eigenvalues $-0.1, -1, -10^{-3}$ and a test vector.
pub fn gen_test_a() -> (Mat<f64>, Mat<f64>) {
    // Generate a test 3x3 matrix with pure real eigs
    let test_m = faer::mat![
        [-1.0e-1, 0.0, 0.0],
        [1.0e-1, -1.0, 0.0],
        [0.0, 1.0, -1.0e-3],
    ];
    // Generate a test vector
    let test_v = faer::mat![[0.1], [0.2], [0.01],];
    (test_m, test_v)
}

/// Test $3 \times 3$ matrix with one real and one complex conjugate eigenvalue pair, and a test vector.
pub fn gen_test_b() -> (Mat<f64>, Mat<f64>) {
    // Generate a test 3x3 matrix with one real eig and
    // conjugate complex eigen pair
    let lambda_c = 1.0;
    let lambda_a = 0.5;
    let lambda_b = 0.1;
    let vs = 10.0;
    let test_m = faer::mat![
        [-lambda_a, -vs, 0.0],
        [lambda_a + vs, -lambda_b, 0.0],
        [0.0, lambda_b, -lambda_c],
    ];
    // eigs = [-1. +0.j       , -0.3+1.2083046j, -0.3-1.2083046j]:
    // Generate a test vector
    let test_v = faer::mat![[0.1], [0.2], [0.01],];
    (test_m, test_v)
}

/// Test $n \times n$ matrix (seeded random $\lambda_i$, diagonal $-\lambda_i$, subdiagonal $\lambda_i$, complex pair from a size 10 coupling of entries $(0,1)$, $(1,0)$) and a random vector.
///
/// # Panics
///
/// Panics if `n < 2`.
pub fn gen_test_c(n: usize) -> (Mat<f64>, Mat<f64>) {
    let mut rng = StdRng::seed_from_u64(42);
    let lambda_scale = 1.0;
    let vs = 10.0;
    let mut test_m = faer::Mat::zeros(n, n);
    for i in 0..n {
        let lambda: f64 = rng.r#gen::<f64>() * lambda_scale;
        test_m[(i, i)] = -lambda;
        if i + 1 < n {
            test_m[(i + 1, i)] = lambda;
        }
    }
    test_m[(1, 0)] += vs;
    test_m[(0, 1)] -= vs;

    // Generate a test vector
    let test_v = faer::Mat::from_fn(n, 1, |_i, _j| rng.r#gen::<f64>());
    (test_m, test_v)
}
