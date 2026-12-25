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
//! Taylor series matrix exponential and phi-function evaluation for dense faer matrices.
//!
//! This module evaluates $\exp(A)$ and $\varphi_k(A)$ for dense real or complex
//! matrices from truncated Taylor series. The phi-functions are obtained from
//! the augmented-matrix (extension) formula combined with Taylor scaling and
//! squaring ([`phik_taylor_ext`], [`matexp_taylor`]). For banded inputs,
//! see [`matexp_banded_ts_ss`] and [`phik_taylor_banded_ext`]. The unscaled
//! [`phik_taylor_banded`] has a lower-bidiagonal shortcut, [`phik_taylor_bidiag`].
//! [`TaylorExpm`] wraps [`phik_taylor_ext`] as a
//! [`crate::matexp_traits::DensePhikvEvaluator`].
//!
//! # References
//!
//! * N. J. Higham, "Functions of Matrices: Theory and Computation", SIAM, 2008.
use faer::prelude::*;
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as tri_matmul};
use faer::{Accum, Par};
use faer::traits::ComplexField;
use faer_traits::math_utils::{abs, add, copy, eps, from_f64, mul, mul_real};
use num_traits::ToPrimitive;
use statrs::function::factorial;
use crate::matexp_traits::DensePhikvEvaluator;
use super::phi_e1_extension;

/// Compute the dense matrix exponential using the Taylor series.
///
/// # Arguments
///
/// * `a` - the matrix
/// * `p` - Taylor polynomial order
/// * `par` - faer parallelism for the dense products
///
fn matexp_ts<T: ComplexField>(
    a: MatRef<T>,
    p: usize,
    par: Par,
) -> Mat<T> {
    let mut m: Mat<T> = a.to_owned();
    let mut m_next = Mat::<T>::zeros(m.nrows(), m.ncols());
    let mut ts_expm: Mat<T> = faer::Mat::identity(m.nrows(), m.ncols());
    let mut fact = factorial::factorial(0 as u64);
    ts_expm = ts_expm / fact;
    for i in 0..p {
        fact *= (i + 1) as f64;
        ts_expm += m.as_ref() / fact;
        matmul(
            m_next.as_mut(),
            Accum::Replace,
            a,
            m.as_ref(),
            from_f64::<T>(1.0),
            par,
        );
        std::mem::swap(&mut m, &mut m_next);
    }
    ts_expm
}

/// Compute the dense matrix exponential using the Taylor series with
/// scaling and squaring.
///
/// # Arguments
///
/// * `a` - the matrix
/// * `p` - Taylor polynomial order
/// * `par` - faer parallelism for the dense products
///
fn matexp_ts_ss<T>(
    a: MatRef<T>,
    p: usize,
    par: Par,
) -> Mat<T>
where
    T: ComplexField,
    T::Real: ToPrimitive,
{
    // compute scaling factor (in powers of 2)
    let s_scale = a
        .norm_max()
        .to_f64()
        .expect("T::Real must be convertible to f64 for Taylor scaling");
    let s = if s_scale > 1.0 {
        s_scale.log2().ceil() as usize
    } else {
        0
    };
    let hs = 1.0 / (2.0_f64).powi(s as i32);

    // compute exp(hs*a)
    let mut matexp_a = matexp_ts((hs * a).as_ref(), p, par);
    let mut matexp_a_next = Mat::<T>::zeros(matexp_a.nrows(), matexp_a.ncols());

    for _ in 0..s {
        matmul(
            matexp_a_next.as_mut(),
            Accum::Replace,
            matexp_a.as_ref(),
            matexp_a.as_ref(),
            from_f64::<T>(1.0),
            par,
        );
        std::mem::swap(&mut matexp_a, &mut matexp_a_next);
    }
    matexp_a
}

/// Computes the matrix phi-function $\varphi_k(Z)$ using a Taylor series with
/// scaling and squaring and the extension formula.
///
/// For $k \ge 1$ the matrix `z` is embedded in the block matrix of size
/// $n(k+1) \times n(k+1)$ with `z` in the top-left block and identity blocks on
/// the first block superdiagonal. Its exponential is computed with a degree-`p`
/// Taylor polynomial and scaling and squaring, and the top-right
/// $n \times n$ block, which equals $\varphi_k(Z)$, is returned. For $k = 0$
/// the matrix exponential $\exp(Z)$ is returned. The scaling power is
/// $\lceil \log_2 \Vert Z_{ext}\Vert_{\max} \rceil$ when the max-norm exceeds one.
///
/// # Arguments
///
/// * `z` - square matrix $Z$
/// * `p` - Taylor polynomial degree for the augmented matrix exponential
/// * `k` - phi-function order
/// * `par` - faer parallelism for the dense products
///
/// # Returns
///
/// The dense matrix $\varphi_k(Z)$, same size as `z`.
///
/// # Panics
///
/// Panics if `z` is not square.
pub fn phik_taylor_ext<T>(z: MatRef<T>, p: usize, k: usize, par: Par) -> Mat<T>
where
    T: ComplexField,
    T::Real: ToPrimitive,
{
    let n = z.nrows();
    let m = z.ncols();
    assert_eq!(n, m, "phik_taylor_ext requires a square matrix");

    let z_ext: Mat<T> = match k {
        0 => z.to_owned(),
        _ => {
            let z_ext_k_nrows = n + (k - 1) * n;
            let z_ext_k_ncols = m;
            let z_ext_nrows = z_ext_k_nrows + n;
            let z_ext_ncols = z_ext_k_ncols + k * n;
            let mut z_ext = Mat::<T>::zeros(z_ext_nrows, z_ext_ncols);
            z_ext.get_mut(0..n, 0..m).copy_from(z);
            z_ext
                .get_mut(0..z_ext_k_nrows, z_ext_k_ncols..)
                .copy_from(Mat::<T>::identity(k * n, k * n));
            z_ext
        }
    };
    let phi_ks = matexp_ts_ss(z_ext.as_ref(), p, par);
    phi_ks.get(0..n, phi_ks.ncols() - n..).to_owned()
}

/// Computes the matrix exponential $\exp(A)$ using the Taylor series.
///
/// Alias to [`phik_taylor_ext`] with $k = 0$.
///
/// # Arguments
///
/// * `a` - square matrix $A$
/// * `p` - taylor series expansion order
/// * `par` - faer parallelism for the dense products
///
/// # Returns
///
/// The dense matrix $\exp(A)$, same size as `a`.
///
/// # Panics
///
/// Panics if `a` is not square.
pub fn matexp_taylor<T>(a: MatRef<T>, p: usize, par: Par) -> Mat<T>
where
    T: ComplexField,
    T::Real: ToPrimitive,
{
    phik_taylor_ext(a, p, 0, par)
}

/// Computes a degree-`p` Taylor approximation of $\varphi_k$ for a square banded matrix.
///
/// The dense input `a` is read only within `bl` subdiagonals and `bu`
/// superdiagonals of the main diagonal. Larger bandwidths are clipped to
/// the matrix dimensions. The returned dense matrix is the sum
/// $\sum_{j=0}^p A^j/(k+j)!$, with $k = 0$ giving the matrix exponential.
/// This routine uses no scaling and squaring, so accuracy degrades for
/// matrices of large norm.
///
/// # Panics
///
/// Panics if `a` is not square.
pub fn phik_taylor_banded<T: ComplexField>(
    a: MatRef<T>,
    bl: usize,
    bu: usize,
    p: usize,
    k: usize,
) -> Mat<T> {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "phik_taylor_banded requires a square matrix");
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    if p == 0 {
        let mut result = Mat::zeros(n, n);
        let constant = from_f64::<T>(1.0 / factorial::factorial(k as u64));
        for col in 0..n {
            result[(col, col)] = copy(&constant);
        }
        return result;
    }
    let band = grow_band((bl, bu), 1, n);
    let diagonals = pack_diagonals(a, band, copy);
    evaluate_banded_taylor(n, band, &diagonals, p, k)
}

// Each packed diagonal starts at (row_offset, col_offset).
type PackedDiagonal<T> = (usize, usize, Vec<T>);

fn pack_diagonals<T>(
    a: MatRef<T>,
    (bl, bu): (usize, usize),
    transform: impl Fn(&T) -> T,
) -> Vec<PackedDiagonal<T>> {
    (0..=bl + bu)
        .map(|band| {
            let row_offset = band.saturating_sub(bu);
            let col_offset = bu.saturating_sub(band);
            let len = a.nrows() - row_offset.max(col_offset);
            let values = (0..len)
                .map(|i| transform(&a[(row_offset + i, col_offset + i)]))
                .collect();
            (row_offset, col_offset, values)
        })
        .collect()
}

fn pack_scaled_diagonals<T: ComplexField>(
    a: MatRef<T>,
    band: (usize, usize),
    scale: f64,
) -> Vec<PackedDiagonal<T>> {
    if scale == 1.0 {
        pack_diagonals(a, band, copy)
    } else {
        let scale = from_f64::<T::Real>(scale);
        pack_diagonals(a, band, |entry| mul_real(entry, &scale))
    }
}

#[inline]
fn evaluate_banded_taylor<T: ComplexField>(
    n: usize,
    (bl, bu): (usize, usize),
    diagonals: &[PackedDiagonal<T>],
    p: usize,
    k: usize,
) -> Mat<T> {
    let mut result = Mat::<T>::zeros(n, n);
    // Keep representable coefficients even when the factorial itself overflows.
    let mut inv_fact = 1.0 / factorial::factorial(k as u64);
    let mut coefficients = Vec::with_capacity(p);
    for j in 1..=p {
        coefficients.push(from_f64::<T>(inv_fact));
        inv_fact /= k as f64 + j as f64;
    }
    let leading = from_f64::<T>(inv_fact);
    let lower_bidiagonal = bl == 1 && bu == 0;
    let mut scratch: Vec<_> = (0..n).map(|_| T::zero_impl()).collect();

    // Evaluate one column at a time in Horner order: v <- A*v + coeff*e_col.
    // Only start..end is active. Choose the starting buffer so the last write
    // lands in the output column.
    for col in 0..n {
        let mut current = result.col_as_slice_mut(col);
        let mut next = scratch.as_mut_slice();
        if p % 2 != 0 {
            std::mem::swap(&mut current, &mut next);
        }
        let mut start = col;
        let mut end = col + 1;
        current[col] = copy(&leading);

        for coefficient in coefficients.iter().rev() {
            let next_start = start.saturating_sub(bu);
            let next_end = (end + bl).min(n);
            if lower_bidiagonal {
                bidiagonal_horner_step(
                    &diagonals[0].2[start..end],
                    &diagonals[1].2[start..next_end - 1],
                    &current[start..end],
                    &mut next[start..next_end],
                    coefficient,
                );
            } else {
                next[next_start..next_end].fill_with(T::zero_impl);
                for (row_offset, col_offset, values) in diagonals {
                    let first = start.saturating_sub(*col_offset);
                    let last = end.saturating_sub(*col_offset).min(values.len());
                    if first >= last {
                        continue;
                    }
                    let dst = &mut next[row_offset + first..row_offset + last];
                    let src = &current[col_offset + first..col_offset + last];
                    for ((dst, src), weight) in dst.iter_mut().zip(src).zip(&values[first..last]) {
                        *dst = add(dst, &mul(weight, src));
                    }
                }
                next[col] = add(&next[col], coefficient);
            }
            std::mem::swap(&mut current, &mut next);
            start = next_start;
            end = next_end;
        }
    }

    result
}

fn bidiagonal_horner_step<T: ComplexField>(
    diagonal: &[T],
    subdiagonal: &[T],
    current: &[T],
    next: &mut [T],
    coefficient: &T,
) {
    next[0] = add(coefficient, &mul(&diagonal[0], &current[0]));

    // Only the interior rows receive contributions from both diagonals.
    let len = current.len();
    for ((next, (d, s)), (current, previous)) in next[1..len]
        .iter_mut()
        .zip(diagonal[1..].iter().zip(subdiagonal))
        .zip(current[1..].iter().zip(current))
    {
        *next = add(&mul(d, current), &mul(s, previous));
    }
    if len < next.len() {
        next[len] = mul(&subdiagonal[len - 1], &current[len - 1]);
    }
}

/// Evaluates the truncated Taylor series for a square lower-bidiagonal matrix.
///
/// Alias to [`phik_taylor_banded`] with `bl = 1` and `bu = 0`.
/// Panics if `a` is not square.
pub fn phik_taylor_bidiag<T: ComplexField>(a: MatRef<T>, p: usize, k: usize) -> Mat<T> {
    phik_taylor_banded(a, 1, 0, p, k)
}

/// Returns the smallest squaring count `s` and the input multiplier $2^{-s}$
/// for a degree-`p` exponential Taylor polynomial and norm bound `norm_1`.
///
/// For $B=2^{-s}A$, let $x$ be `norm_1` scaled by $2^{-s}$. Then
/// $\delta=e^{2x}x^{p+1}/(p+1)!$ bounds $\|e^{-B}T_p(B)-I\|_1$.
/// The test uses $\delta/(x(1-\delta))$ as a bound on relative backward
/// error, using that the bound increases with $x$. This does not account
/// for floating-point roundoff during squaring.
///
/// # Panics
///
/// Panics unless `norm_1` is finite and nonnegative, `p` is positive, and
/// `tol` is finite and positive, or if the required multiplier underflows.
pub fn phik_taylor_scaling(norm_1: f64, p: usize, tol: f64) -> (usize, f64) {
    assert!(norm_1.is_finite() && norm_1 >= 0.0, "invalid Taylor norm");
    assert!(p > 0, "Taylor degree must be positive");
    assert!(tol.is_finite() && tol > 0.0, "invalid Taylor tolerance");
    if norm_1 == 0.0 {
        return (0, 1.0);
    }

    // δ/(x(1-δ)) <= tol iff δ/x <= tol/(1+tol*x). Compare in logs
    // to avoid over/underflow, halving exactly to test each dyadic scale.
    let log_factorial = factorial::ln_factorial(p as u64) + (p as f64 + 1.0).ln();
    let log_tol = tol.ln();
    let exceeds_bound = |x: f64| {
        let log_x = x.ln();
        let tol_x = tol * x;
        let log_limit = if tol_x.is_infinite() {
            // Here 1 + tol*x is indistinguishable from tol*x in f64.
            -log_x
        } else {
            log_tol - tol_x.ln_1p()
        };
        2.0 * x + p as f64 * log_x - log_factorial > log_limit
    };
    let mut x = norm_1;
    let mut s = 0;
    let mut scale = 1.0;
    while exceeds_bound(x) {
        s += 1;
        x *= 0.5;
        scale *= 0.5;
        assert!(scale > 0.0, "Taylor scaling multiplier underflowed");
    }
    (s, scale)
}

// faer's Mat::norm_l1 sums all entries; the induced norm needs the
// maximum column sum instead. Respect the same band as the Taylor kernel.
fn banded_norm_1<T: ComplexField>(a: MatRef<T>, (bl, bu): (usize, usize)) -> f64
where
    T::Real: ToPrimitive,
{
    let mut norm = 0.0_f64;
    for col in 0..a.ncols() {
        let rows = col.saturating_sub(bu)..col.saturating_add(bl).saturating_add(1).min(a.nrows());
        let sum = rows
            .map(|row| {
                abs(&a[(row, col)])
                    .to_f64()
                    .expect("Taylor norm must convert to f64")
            })
            .sum::<f64>();
        assert!(
            sum.is_finite(),
            "Taylor band must have a finite column norm"
        );
        norm = norm.max(sum);
    }
    norm
}

/// Computes $\exp(A)$ of a square dense banded matrix using a degree-`p`
/// Taylor seed and scaling and squaring. Only `bl` subdiagonals and `bu`
/// superdiagonals of `a`, plus its main diagonal, are read. For `p == 0`,
/// returns the constant Taylor polynomial $I$.
///
/// Panics if `a` is not square or its band does not have a finite 1-norm.
pub fn matexp_banded_ts_ss<T: ComplexField>(
    a: MatRef<T>,
    bl: usize,
    bu: usize,
    p: usize,
    par: Par,
) -> Mat<T>
where
    T::Real: ToPrimitive,
{
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "matexp_banded_ts_ss requires a square matrix");
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    if p == 0 {
        return Mat::identity(n, n);
    }
    let input_band = grow_band((bl, bu), 1, n);
    let tol = eps::<T::Real>()
        .to_f64()
        .expect("Taylor epsilon must convert to f64");
    let (s, h) = phik_taylor_scaling(banded_norm_1(a, input_band), p, tol);
    let diagonals = pack_scaled_diagonals(a, input_band, h);
    let mut result = evaluate_banded_taylor(n, input_band, &diagonals, p, 0);
    if s == 0 {
        return result;
    }
    let mut band = grow_band(input_band, p, n);
    if band == (0, 0) {
        for i in 0..n {
            for _ in 0..s {
                result[(i, i)] = mul(&result[(i, i)], &result[(i, i)]);
            }
        }
        return result;
    }
    let mut next = Mat::zeros(n, n);
    for _ in 0..s {
        banded_product(&mut next, &result, &result, band, par);
        std::mem::swap(&mut result, &mut next);
        band = grow_band(band, 2, n);
    }
    result
}

/// Computes $\varphi_k(Z)$ of a square dense banded matrix using scaling
/// and squaring on the identity-block extension. Only the declared band of
/// `z` is read, and the extension is represented by its top-row blocks.
/// Each starting block uses a degree-`p` Taylor polynomial in the scaled `z`.
/// For `p == 0`, returns the constant Taylor polynomial $I/k!$.
/// For `k == 0` this is [`matexp_banded_ts_ss`].
///
/// Panics if `z` is not square or its band does not have a finite 1-norm.
pub fn phik_taylor_banded_ext<T: ComplexField>(
    z: MatRef<T>,
    bl: usize,
    bu: usize,
    p: usize,
    k: usize,
    par: Par,
) -> Mat<T>
where
    T::Real: ToPrimitive,
{
    if k == 0 {
        return matexp_banded_ts_ss(z, bl, bu, p, par);
    }
    let n = z.nrows();
    assert_eq!(
        n,
        z.ncols(),
        "phik_taylor_banded_ext requires a square matrix"
    );
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    if p == 0 {
        return phik_taylor_banded(z, bl, bu, p, k);
    }
    let input_band = grow_band((bl, bu), 1, n);
    let tol = eps::<T::Real>()
        .to_f64()
        .expect("Taylor epsilon must convert to f64");
    let (s, h) = phik_taylor_scaling(banded_norm_1(z, input_band).max(1.0), p, tol);
    let diagonals = pack_scaled_diagonals(z, input_band, h);
    if s == 0 {
        return evaluate_banded_taylor(n, input_band, &diagonals, p, k);
    }

    // Cancel the factor h^j from each extension block analytically. The
    // stored blocks are F_j = phi_j(hZ), so even very small h does not
    // underflow the off-diagonal blocks merely from the scaling.
    let mut blocks: Vec<_> = (0..=k)
        .map(|j| evaluate_banded_taylor(n, input_band, &diagonals, p, j))
        .collect();
    let mut next = Mat::zeros(n, n);
    let mut band = grow_band(input_band, p, n);
    let inverse_factorials: Vec<_> = (0..k)
        .map(|j| from_f64::<T::Real>(1.0 / factorial::factorial(j as u64)))
        .collect();

    for step in 1..=s {
        let last = step == s;
        let output_band = grow_band(band, 2, n);
        // Descending order keeps F_0 through F_j from the old step available.
        let first_order = if last { k } else { 1 };
        for j in (first_order..=k).rev() {
            banded_product(&mut next, &blocks[0], &blocks[j], band, par);
            let half_power = from_f64::<T::Real>(dyadic_scale(j));
            for col in 0..n {
                let first = col.saturating_sub(band.1);
                let end = (col + band.0 + 1).min(n);
                let dst = next.col_as_slice_mut(col);
                // F_j(2hZ) = 2^-j * (E*F_j + sum_l F_l/(j-l)!).
                for (block, weight) in blocks[1..=j]
                    .iter()
                    .zip(inverse_factorials[..j].iter().rev())
                {
                    let src = &block.col_as_slice(col)[first..end];
                    for (dst, src) in dst[first..end].iter_mut().zip(src) {
                        *dst = add(dst, &mul_real(src, weight));
                    }
                }
                let output_first = col.saturating_sub(output_band.1);
                let output_end = (col + output_band.0 + 1).min(n);
                for dst in &mut dst[output_first..output_end] {
                    *dst = mul_real(dst, &half_power);
                }
            }
            std::mem::swap(&mut blocks[j], &mut next);
        }
        if last {
            break;
        }
        banded_product(&mut next, &blocks[0], &blocks[0], band, par);
        std::mem::swap(&mut blocks[0], &mut next);
        band = output_band;
    }
    blocks.pop().unwrap()
}

fn dyadic_scale(exponent: usize) -> f64 {
    libm::scalbn(1.0, -(exponent.min(1075) as i32))
}

fn grow_band((bl, bu): (usize, usize), factor: usize, n: usize) -> (usize, usize) {
    (
        bl.saturating_mul(factor).min(n - 1),
        bu.saturating_mul(factor).min(n - 1),
    )
}

// Both inputs have the same bandwidth bound. The destination is initially
// zero outside the band and reused only as that bound grows.
fn banded_product<T: ComplexField>(
    out: &mut Mat<T>,
    lhs: &Mat<T>,
    rhs: &Mat<T>,
    (bl, bu): (usize, usize),
    par: Par,
) {
    let n = lhs.nrows();
    let diagonal_count = bl + bu + 1;
    if bl == 0 && bu == 0 {
        for i in 0..n {
            out[(i, i)] = mul(&lhs[(i, i)], &rhs[(i, i)]);
        }
    } else if matches!(par, Par::Seq) && diagonal_count <= n / 4 + 1 {
        // A conservative crossover from serial product timings. Let faer
        // handle wider bands and requests for parallel multiplication.
        let (output_bl, output_bu) = grow_band((bl, bu), 2, n);
        for col in 0..n {
            let dst = out.col_as_slice_mut(col);
            dst[col.saturating_sub(output_bu)..(col + output_bl + 1).min(n)]
                .fill_with(T::zero_impl);
            let rhs_col = rhs.col_as_slice(col);
            for inner in col.saturating_sub(bu)..(col + bl + 1).min(n) {
                let first = inner.saturating_sub(bu);
                let end = (inner + bl + 1).min(n);
                let src = &lhs.col_as_slice(inner)[first..end];
                let weight = &rhs_col[inner];
                for (dst, src) in dst[first..end].iter_mut().zip(src) {
                    *dst = add(dst, &mul(src, weight));
                }
            }
        }
    } else if bl == 0 || bu == 0 {
        let shape = if bu == 0 {
            BlockStructure::TriangularLower
        } else {
            BlockStructure::TriangularUpper
        };
        tri_matmul(
            out.as_mut(),
            shape,
            Accum::Replace,
            lhs.as_ref(),
            shape,
            rhs.as_ref(),
            shape,
            T::one_impl(),
            par,
        );
    } else {
        matmul(
            out.as_mut(),
            Accum::Replace,
            lhs.as_ref(),
            rhs.as_ref(),
            T::one_impl(),
            par,
        );
    }
}

/// Dense Taylor series evaluator of the phi-function vector products $\varphi_k(A \Delta t) v$.
///
/// Implements [`crate::matexp_traits::DensePhikvEvaluator`] by forming the
/// dense matrix $\varphi_k(A \Delta t)$ with [`phik_taylor_ext`] and multiplying it with
/// the given vector(s).
#[derive(Debug)]
pub struct TaylorExpm {
    order: usize,
}

impl TaylorExpm {
    /// Creates an Taylor series Phi-function evaluator with Taylor degree `p`
    pub fn new(p: usize) -> Self {
        Self { order: p }
    }
}

impl<T> DensePhikvEvaluator<T> for TaylorExpm
where
    T: ComplexField,
    T::Real: ToPrimitive,
{
    fn apply_phi_k(&self, a: MatRef<T>, dt: f64, v0: MatRef<T>, k: usize, par: Par) -> Mat<T> {
        let phi_k = phik_taylor_ext((Scale(from_f64::<T>(dt)) * a).as_ref(), self.order, k, par);
        let mut out = Mat::zeros(phi_k.nrows(), v0.ncols());
        matmul(out.as_mut(), Accum::Replace, phi_k.as_ref(), v0, T::one_impl(), par);
        out
    }
}

/// Taylor series evaluator of $\varphi_k(A t)v$ for dense banded matrices.
///
/// Uses [`phik_taylor_banded_ext`] to form $\varphi_k(A t)$ and applies it
/// to the given vector or matrix of column vectors. The action on $e_1$
/// uses a compact banded extension of size $n+k$.
///
/// The caller is responsible for setting `bl` (lower bandwidth) and `bu`
/// (upper bandwidth) to cover all nonzero entries of `A`. Entries outside
/// the declared band are ignored by the Taylor evaluation.
#[derive(Debug)]
pub struct TaylorBandedExpm {
    order: usize,
    bl: usize,
    bu: usize,
}

impl TaylorBandedExpm {
    /// Creates an evaluator with Taylor degree `p`, `bl` subdiagonals, and
    /// `bu` superdiagonals.
    pub fn new(p: usize, bl: usize, bu: usize) -> Self {
        Self { order: p, bl, bu }
    }
}

impl<T> DensePhikvEvaluator<T> for TaylorBandedExpm
where
    T: ComplexField,
    T::Real: ToPrimitive,
{
    fn apply_phi_k(&self, a: MatRef<T>, dt: f64, v0: MatRef<T>, k: usize, par: Par) -> Mat<T> {
        let scaled_a = Scale(from_f64::<T>(dt)) * a;
        let phi_k = phik_taylor_banded_ext(scaled_a.as_ref(), self.bl, self.bu, self.order, k, par);
        let mut out = Mat::zeros(phi_k.nrows(), v0.ncols());
        matmul(out.as_mut(), Accum::Replace, phi_k.as_ref(), v0, T::one_impl(), par);
        out
    }

    fn apply_phi_k_e1(&self, a: MatRef<T>, dt: f64, k: usize, par: Par) -> Mat<T> {
        if k == 0 {
            return matexp_banded_ts_ss((dt * a).as_ref(), self.bl, self.bu, 16, par)
                .col(0).as_mat().to_owned();
        }
        let ext = phi_e1_extension(a, dt, k, (self.bl, self.bu));
        // The chain uses the first k powers before the Taylor series in A starts.
        matexp_banded_ts_ss(ext.as_ref(), self.bl.max(1), self.bu, 16 + k, par)
            .get(k.., ..1).to_owned()
    }
}

#[cfg(test)]
mod test_matexp_taylor {
    use super::*;
    use crate::{
        mat_utils::{mat_mat_approx_eq, random_mat_normal},
        matexp_dense::pade::{matexp, phi_ext},
    };
    use faer::c64;

    #[test]
    fn test_taylor_phi_k() {
        let dense_a: Mat<f64> = random_mat_normal(5, 5);
        for k in 0..=3 {
            let pade_phi_k = phi_ext(dense_a.as_ref(), k, Par::Seq);
            let taylor_phi_k = phik_taylor_ext(dense_a.as_ref(), 16, k, Par::Seq);
            mat_mat_approx_eq(taylor_phi_k.as_ref(), pade_phi_k.as_ref(), 1e-9);
        }
    }

    #[test]
    fn test_taylor_banded_expm_apply_phi_k() {
        let a = faer::mat![[-2.0_f64, 0.5, 0.75], [0.25, -1.5, 0.5], [0.0, 0.25, -1.0]];
        let v = faer::mat![[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]];
        let dt = 0.75;
        let scaled_a = dt * a.as_ref();
        let evaluator = TaylorBandedExpm::new(16, 1, 2);
        for k in [0, 2] {
            let actual = evaluator.apply_phi_k(a.as_ref(), dt, v.as_ref(), k, Par::Seq);
            let expected = phi_ext(scaled_a.as_ref(), k, Par::Seq) * v.as_ref();
            mat_mat_approx_eq(actual.as_ref(), expected.as_ref(), 1e-12);
        }
    }

    #[test]
    fn test_compact_banded_taylor_phi_k_e1() {
        let clean = faer::mat![[-2.0_f64, 0.5, 0.0], [0.0, -1.5, 0.25], [0.0, 0.0, -1.0]];
        let mut input = clean.clone();
        input[(1, 0)] = 30.0;
        input[(0, 2)] = 50.0;
        let eval = TaylorBandedExpm::new(16, 0, 1);
        for dt in [-0.75, 0.0, 3.0] {
            let z = dt * clean.as_ref();
            for k in [0, 1, 3, 20, 170] {
                let reference = phik_taylor_banded_ext(z.as_ref(), 0, 1, 16, k, Par::Seq);
                let expected = reference.get(.., ..1);
                let actual = eval.apply_phi_k_e1(input.as_ref(), dt, k, Par::Seq);
                assert_eq!(actual.shape(), (3, 1));
                let error = (actual.as_ref() - expected).norm_max() / expected.norm_max();
                assert!(error < 1e-11, "dt={dt}, k={k}, relative error={error}");
            }
        }
    }

    #[test]
    fn test_taylor_explicit_degree() {
        let a = faer::mat![[0.5_f64]];
        // With no scaling, the degree-one augmented Taylor polynomial is I + Z_ext.
        assert_eq!(phik_taylor_ext(a.as_ref(), 1, 0, Par::Seq)[(0, 0)], 1.5);
        assert_eq!(phik_taylor_ext(a.as_ref(), 1, 1, Par::Seq)[(0, 0)], 1.0);

        assert_eq!(matexp_banded_ts_ss(a.as_ref(), 0, 0, 0, Par::Seq)[(0, 0)], 1.0);
        assert_eq!(phik_taylor_banded_ext(a.as_ref(), 0, 0, 0, 2, Par::Seq)[(0, 0)], 0.5);
    }

    #[test]
    fn test_taylor_matexp_real_scaling_and_squaring() {
        let a = faer::mat![[0.0_f64, -4.0], [4.0, 0.0]];

        let taylor = matexp_taylor(a.as_ref(), 16, Par::Seq);
        let pade = matexp(a.as_ref(), 1.0, Par::Seq);

        mat_mat_approx_eq(taylor.as_ref(), pade.as_ref(), 1e-12);
    }

    #[test]
    fn test_taylor_matexp_real_diagonal() {
        let a = faer::mat![[1.0_f64, 0.0], [0.0, -2.0]];

        let taylor = matexp_taylor(a.as_ref(), 16, Par::Seq);
        let pade = matexp(a.as_ref(), 1.0, Par::Seq);

        mat_mat_approx_eq(taylor.as_ref(), pade.as_ref(), 1e-12);
    }

    #[test]
    fn test_taylor_matexp_real_banded() {
        let a = faer::mat![
            [-0.20_f64, 0.25, 0.10, 0.00, 0.00, 0.00],
            [0.15, -0.10, 0.20, 0.05, 0.00, 0.00],
            [0.00, 0.22, -0.30, 0.18, 0.10, 0.00],
            [0.00, 0.00, 0.12, -0.15, 0.20, 0.08],
            [0.00, 0.00, 0.00, 0.16, -0.25, 0.15],
            [0.00, 0.00, 0.00, 0.00, 0.20, -0.15],
        ];

        let taylor = phik_taylor_banded(a.as_ref(), 1, 2, 24, 0);
        let pade = matexp(a.as_ref(), 1.0, Par::Seq);

        // The full comparison includes fill-in beyond both input bandwidths.
        mat_mat_approx_eq(taylor.as_ref(), pade.as_ref(), 1e-12);
    }

    #[test]
    fn test_phik_taylor_scaling() {
        let p = 16;
        let tol = f64::EPSILON;
        assert_eq!(phik_taylor_scaling(0.0, p, tol), (0, 1.0));
        assert_eq!(phik_taylor_scaling(2.0, 100, f64::MAX), (0, 1.0));
        for norm in [0.001_f64, 1.0, 7.0, 100.0, 1e100] {
            let (s, h) = phik_taylor_scaling(norm, p, tol);
            assert_eq!(h, dyadic_scale(s));
            let bound = |x: f64| {
                let tail =
                    (2.0 * x).exp() * x.powi(p as i32 + 1) / factorial::factorial(p as u64 + 1);
                if tail < 1.0 {
                    tail / (x * (1.0 - tail))
                } else {
                    f64::INFINITY
                }
            };
            assert!(bound(h * norm) <= tol);
            assert!(s == 0 || bound(2.0 * h * norm) > tol);
        }
        // Tolerance immediately either side of the boundary at x = 0.5.
        let x = 0.5_f64;
        let delta = (2.0 * x).exp() * x.powi(p as i32 + 1) / factorial::factorial(p as u64 + 1);
        let threshold = delta / (x * (1.0 - delta));
        assert_eq!(
            phik_taylor_scaling(x, p, threshold * (1.0 + 1e-12)),
            (0, 1.0)
        );
        assert_eq!(
            phik_taylor_scaling(x, p, threshold * (1.0 - 1e-12)),
            (1, 0.5)
        );
    }

    #[test]
    fn test_phik_taylor_banded_ext_against_pade() {
        let empty = Mat::<f64>::zeros(0, 0);
        assert_eq!(
            matexp_banded_ts_ss(empty.as_ref(), 1, 2, 16, Par::Seq).nrows(),
            0
        );
        assert_eq!(
            phik_taylor_banded_ext(empty.as_ref(), 1, 2, 16, 3, Par::Seq).nrows(),
            0
        );

        // In single precision even the norm of the extension needs no scaling here.
        assert_eq!(phik_taylor_scaling(1.0, 16, f32::EPSILON as f64), (0, 1.0));
        let zero = Mat::<f32>::zeros(2, 2);
        let phi3 = phik_taylor_banded_ext(zero.as_ref(), 1, 1, 16, 3, Par::Seq);
        mat_mat_approx_eq(
            phi3.as_ref(),
            (Mat::<f32>::identity(2, 2) / 6.0).as_ref(),
            1e-7,
        );

        let a = faer::mat![
            [-2.0_f64, 1.0, 0.25, 0.0],
            [0.5, -2.5, -0.5, 0.25],
            [0.0, 0.5, -3.0, -0.5],
            [0.0, 0.0, 1.0, -3.5],
        ];
        for (bl, bu) in [(0, 0), (1, 0), (0, 2), (1, 2)] {
            for scale in [0.05, 4.0] {
                let clean = Mat::from_fn(4, 4, |r, c| {
                    if r.saturating_sub(c) <= bl && c.saturating_sub(r) <= bu {
                        scale * a[(r, c)]
                    } else {
                        0.0
                    }
                });
                let input = Mat::from_fn(4, 4, |r, c| {
                    if r.saturating_sub(c) <= bl && c.saturating_sub(r) <= bu {
                        clean[(r, c)]
                    } else {
                        f64::NAN
                    }
                });
                let norm = banded_norm_1(input.as_ref(), (bl, bu));
                if scale < 1.0 {
                    assert_eq!(phik_taylor_scaling(norm, 16, f64::EPSILON).0, 0);
                } else {
                    assert!(phik_taylor_scaling(norm, 16, f64::EPSILON).0 > 1);
                }
                for k in 0..=3 {
                    let actual = phik_taylor_banded_ext(input.as_ref(), bl, bu, 16, k, Par::Seq);
                    let expected = phi_ext(clean.as_ref(), k, Par::Seq);
                    mat_mat_approx_eq(actual.as_ref(), expected.as_ref(), 1e-12);
                }
            }
        }

        // The first squaring can use the narrow kernel, and the wider
        // subsequent squarings must preserve the same triangular result.
        let a = Mat::from_fn(72, 72, |row, col| match row.checked_sub(col) {
            Some(0) => -4.0_f64,
            Some(1) => 0.5,
            _ => 0.0,
        });
        let pade_exp = matexp(a.as_ref(), 1.0, Par::Seq);
        let pade_phi = phi_ext(a.as_ref(), 2, Par::Seq);
        for p in [12, 16] {
            let exp = matexp_banded_ts_ss(a.as_ref(), 1, 0, p, Par::Seq);
            mat_mat_approx_eq(exp.as_ref(), pade_exp.as_ref(), 1e-12);
            let phi = phik_taylor_banded_ext(a.as_ref(), 1, 0, p, 2, Par::Seq);
            mat_mat_approx_eq(phi.as_ref(), pade_phi.as_ref(), 1e-12);
        }
    }

    #[test]
    fn test_phik_taylor_banded_ext_complex() {
        let a = faer::mat![
            [c64::new(-1.0, 0.0), c64::new(0.0, 6.0), c64::new(0.0, 0.0)],
            [c64::new(0.0, 6.0), c64::new(-1.0, 0.0), c64::new(0.5, 0.0)],
            [c64::new(0.0, 0.0), c64::new(0.0, -1.0), c64::new(-2.0, 0.0)],
        ];
        for k in 0..=3 {
            let actual = phik_taylor_banded_ext(a.transpose(), 1, 1, 16, k, Par::Seq);
            let expected = phi_ext(a.transpose(), k, Par::Seq);
            for col in 0..a.ncols() {
                for row in 0..a.nrows() {
                    assert!((actual[(row, col)] - expected[(row, col)]).norm() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_taylor_matexp_complex() {
        let a = faer::mat![
            [c64::new(0.0, 0.0), c64::new(0.0, 1.0)],
            [c64::new(0.0, 1.0), c64::new(0.0, 0.0)],
        ];

        let taylor = matexp_taylor(a.as_ref(), 16, Par::Seq);
        let pade = matexp(a.as_ref(), 1.0, Par::Seq);

        for j in 0..a.ncols() {
            for i in 0..a.nrows() {
                assert!(
                    (taylor[(i, j)] - pade[(i, j)]).norm() < 1e-12,
                    "entry ({i}, {j}) differs: Taylor = {:?}, Pade = {:?}",
                    taylor[(i, j)],
                    pade[(i, j)]
                );
            }
        }
    }
}
