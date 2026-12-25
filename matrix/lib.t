//! Matrices of floats, `f32`s or `f64`s, row by row, and the products a
//! neural network needs: `mul` (`a b`), `mul_tn` (`aᵀ b`) and `mul_nt`
//! (`a bᵀ`).
//!
//! ```
//! use matrix::{Matrix, mul};
//!
//! let mut a: Matrix<f32> = Matrix::zeros(2, 3); // 2 rows of 3
//! a.set(1, 2, 5.0);                             // row 1, column 2
//! let b = Matrix::filled(3, 4, 2.0);
//! let c = mul(&a, &b); // 2 by 4, as `b` has 3 rows
//! assert(c.get(1, 0) == 10.0);
//! assert(c.get(0, 0) == 0.0);
//! ```
//!
//! Every element of a product is a sum in order: `c[i][j]` adds `a[i][k] *
//! b[k][j]` to 0, `k` from 0 up, each product rounded, then each sum. So a
//! product is the same to the bit on every machine, and the same as a
//! program in another language that adds in that order. The loops run `i`,
//! `k`, `j`, so the innermost is `c[i][j] += a[i][k] * b[k][j]` along a
//! row of `c` and one of `b`, which a C compiler does several `j`s at a
//! time without changing any sum's order; and nothing reads down a
//! column, which would miss the cache.
//!
//! The shapes are in the types: `mul(a, b)` asks for `b.rows() ==
//! a.cols()`, and its result says it's `a.rows()` by `b.cols()`, so a
//! caller that knows its shapes proves they fit, and nothing checks them
//! again at run time.
#![warn(implicit_panics)]

use alloc::list::List;
use core::num::{Float, checked_mul};

/// `rows` by `cols` values, row by row: the element in row `i`, column
/// `j` is `as_slice()[i * cols() + j]`. Its values are a float's type, `f32`
/// or `f64`, wherever there's arithmetic.
#[derive(Discard where F: Discard, Send where F: Send, Sync where F: Sync)]
export struct Matrix<F> { rows: usize, cols: usize, data: { d: List<F> | d.len() == rows * cols } }

impl<F> Matrix<F> {
    /// How many rows it has.
    #[measure]
    export fn rows(&self) -> usize { self.rows }

    /// How many columns it has.
    #[measure]
    export fn cols(&self) -> usize { self.cols }

    /// A matrix `rows` by `cols` of `data`, row by row.
    export fn from_list(
        rows: usize,
        cols: usize,
        data: { d: List<F> | d.len() == rows * cols },
    ) -> { m: Matrix<F> | m.rows() == rows && m.cols() == cols } { Matrix { rows, cols, data } }

    /// Its elements, row by row, as `from_list` takes them.
    export fn into_list(self) -> { d: List<F> | d.len() == self.rows() * self.cols() } { self.data }

    /// Every element, row by row.
    export fn as_slice(&self) -> { s: &[F] | s.len() == self.rows() * self.cols() } {
        self.data.as_slice()
    }

    /// Every element, row by row, to change.
    export fn as_mut_slice(
        &mut self,
    ) -> { s: &mut [F] | s.len() == old(self.rows()) * old(self.cols()) }
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    { self.data.as_mut_slice() }

    /// Row `i`.
    export fn row(
        &self,
        i: { i: usize | i < self.rows() },
    ) -> { r: &[F] | r.len() == self.cols() } {
        let start = i * self.cols;
        self.data.slice(start..start + self.cols)
    }

    /// Row `i`, to change.
    export fn row_mut(
        &mut self,
        i: { i: usize | i < self.rows() },
    ) -> { r: &mut [F] | r.len() == old(self.cols()) }
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    {
        let start = i * self.cols;
        self.data.slice_mut(start..start + self.cols)
    }
}

impl<F: Copy> Matrix<F> {
    /// `rows` by `cols` of `v`. Panics if that's more elements than a
    /// `usize` counts, which no memory holds.
    export fn filled(
        rows: usize,
        cols: usize,
        v: F,
    ) -> { m: Matrix<F> | m.rows() == rows && m.cols() == cols } with {alloc, panic} {
        match checked_mul(rows, cols) {
            Some(n) => Matrix { rows, cols, data: List::filled(n, v) },
            None => panic("a matrix with more elements than a `usize` counts"),
        }
    }

    /// The same matrix again, its elements copied.
    export fn copy(&self) -> { m: Matrix<F> | m.rows() == self.rows() && m.cols() == self.cols() }
    with alloc
    { Matrix { rows: self.rows, cols: self.cols, data: List::from_slice(self.data.as_slice()) } }

    /// The element in row `i`, column `j`.
    export fn get(
        &self,
        i: { i: usize | i < self.rows() },
        j: { j: usize | j < self.cols() },
    ) -> F { self.data[i * self.cols + j] }

    /// Makes the element in row `i`, column `j` `v`.
    export fn set(
        &mut self,
        i: { i: usize | i < self.rows() },
        j: { j: usize | j < self.cols() },
        v: F,
    ) ensures self.rows() == old(self.rows()) && self.cols() == old(self.cols()) {
        let p = i * self.cols + j;
        self.data[p] = v;
    }
}

impl<F: Float> Matrix<F> {
    /// `rows` by `cols` zeros. Panics if that's more elements than a
    /// `usize` counts.
    export fn zeros(
        rows: usize,
        cols: usize,
    ) -> { m: Matrix<F> | m.rows() == rows && m.cols() == cols } with {alloc, panic} {
        Matrix::filled(rows, cols, 0.0)
    }

    /// The same elements, row by row, as a matrix `rows` by `cols`, or
    /// `None` unless that's as many.
    export fn reshape(
        self,
        rows: usize,
        cols: usize,
    ) -> Option<{ m: Matrix<F> | m.rows() == rows && m.cols() == cols }> {
        let Some(n) = checked_mul(rows, cols) else {
            return None;
        };
        if n != self.data.len() {
            return None;
        }
        Some(Matrix { rows, cols, data: self.data })
    }

    /// Its transpose: `cols` by `rows`, the element in row `j`, column `i`
    /// this one's in row `i`, column `j`.
    export fn transpose(
        &self,
    ) -> { t: Matrix<F> | t.rows() == self.cols() && t.cols() == self.rows() } with {alloc, panic} {
        let mut t = Matrix::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.set(j, i, self.get(i, j));
            }
        }
        t
    }

    /// Multiplies every element by `s`.
    export fn scale(&mut self, s: F)
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    {
        let d = self.as_mut_slice();
        for i in 0..d.len() {
            d[i] = d[i] * s;
        }
    }

    /// Adds `v` to every row: `self[i][j] += v[j]`.
    export fn add_row(&mut self, v: { v: &[F] | v.len() == self.cols() })
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    {
        for i in 0..self.rows {
            add(self.row_mut(i), v);
        }
    }

    /// Adds every row to `sum`, row 0 first: `sum[j] += self[i][j]`, `i`
    /// from 0 up.
    export fn sum_rows(&self, sum: { s: &mut [F] | s.len() == self.cols() }) {
        for i in 0..self.rows {
            add(sum, self.row(i));
        }
    }

    /// The column of the greatest element of row `i`, the first of those
    /// if several are, or 0 if it has none. A NaN is never the greatest.
    export fn argmax(&self, i: { i: usize | i < self.rows() }) -> usize {
        let r = self.row(i);
        let mut best: usize = 0;
        let mut j: usize = 1;
        while j < r.len() invariant best < j {
            if r[j] > r[best] {
                best = j;
            }
            j = j + 1;
        }
        best
    }
}

/// `y[j] += a * x[j]` for each `j`: the product rounded, then the sum.
export fn axpy<F: Float>(y: &mut [F], a: F, x: { x: &[F] | x.len() == y.len() }) {
    for j in 0..y.len() {
        y[j] = y[j] + a * x[j];
    }
}

/// `y[j] += a[0] * x0[j]`, then `a[1] * x1[j]`, `a[2] * x2[j]` and `a[3] *
/// x3[j]`, for each `j`: four `axpy`s, the same sums in the same order, but
/// with `y` read and written once.
export fn axpy4<F: Float>(
    y: &mut [F],
    a: [F; 4],
    x0: { x: &[F] | x.len() == y.len() },
    x1: { x: &[F] | x.len() == y.len() },
    x2: { x: &[F] | x.len() == y.len() },
    x3: { x: &[F] | x.len() == y.len() },
) {
    for j in 0..y.len() {
        y[j] = y[j] + a[0] * x0[j] + a[1] * x1[j] + a[2] * x2[j] + a[3] * x3[j];
    }
}

/// `y[j] += x[j]` for each `j`.
export fn add<F: Float>(y: &mut [F], x: { x: &[F] | x.len() == y.len() }) {
    for j in 0..y.len() {
        y[j] = y[j] + x[j];
    }
}

/// `a b`: `a.rows()` by `b.cols()`, the element in row `i`, column `j`
/// `a[i][k] * b[k][j]` added to 0, `k` from 0 up.
export fn mul<F: Float>(
    a: &Matrix<F>,
    b: { b: &Matrix<F> | b.rows() == a.cols() },
) -> { c: Matrix<F> | c.rows() == a.rows() && c.cols() == b.cols() } with {alloc, panic} {
    let mut c = Matrix::zeros(a.rows(), b.cols());
    mul_add(a, b, &mut c);
    c
}

/// Adds `a b` to `c`: `c[i][j] += a[i][k] * b[k][j]`, `k` from 0 up.
export fn mul_add<F: Float>(
    a: &Matrix<F>,
    b: { b: &Matrix<F> | b.rows() == a.cols() },
    c: { c: &mut Matrix<F> | c.rows() == a.rows() && c.cols() == b.cols() },
) ensures c.rows() == old(c.rows()) && c.cols() == old(c.cols()) {
    for i in 0..a.rows() {
        let ai = a.row(i);
        let ci = c.row_mut(i);
        let mut k: usize = 0;
        while ai.len() - k >= 4 invariant k <= ai.len() {
            let x = [ai[k], ai[k + 1], ai[k + 2], ai[k + 3]];
            axpy4(ci, x, b.row(k), b.row(k + 1), b.row(k + 2), b.row(k + 3));
            k = k + 4;
        }
        while k < ai.len() {
            axpy(ci, ai[k], b.row(k));
            k = k + 1;
        }
    }
}

/// `aᵀ b`: `a.cols()` by `b.cols()`, the element in row `i`, column `j`
/// `a[k][i] * b[k][j]` added to 0, `k` from 0 up.
export fn mul_tn<F: Float>(
    a: &Matrix<F>,
    b: { b: &Matrix<F> | b.rows() == a.rows() },
) -> { c: Matrix<F> | c.rows() == a.cols() && c.cols() == b.cols() } with {alloc, panic} {
    let mut c = Matrix::zeros(a.cols(), b.cols());
    mul_tn_add(a, b, &mut c);
    c
}

/// Adds `aᵀ b` to `c`: `c[i][j] += a[k][i] * b[k][j]`, `k` from 0 up.
export fn mul_tn_add<F: Float>(
    a: &Matrix<F>,
    b: { b: &Matrix<F> | b.rows() == a.rows() },
    c: { c: &mut Matrix<F> | c.rows() == a.cols() && c.cols() == b.cols() },
) ensures c.rows() == old(c.rows()) && c.cols() == old(c.cols()) {
    let mut k: usize = 0;
    while a.rows() - k >= 4 invariant k <= a.rows() {
        let (a0, a1, a2, a3) = (a.row(k), a.row(k + 1), a.row(k + 2), a.row(k + 3));
        let (b0, b1, b2, b3) = (b.row(k), b.row(k + 1), b.row(k + 2), b.row(k + 3));
        for i in 0..a0.len() {
            axpy4(c.row_mut(i), [a0[i], a1[i], a2[i], a3[i]], b0, b1, b2, b3);
        }
        k = k + 4;
    }
    while k < a.rows() {
        let ak = a.row(k);
        let bk = b.row(k);
        for i in 0..ak.len() {
            axpy(c.row_mut(i), ak[i], bk);
        }
        k = k + 1;
    }
}

/// `a bᵀ`: `a.rows()` by `b.rows()`, the element in row `i`, column `j`
/// `a[i][k] * b[j][k]` added to 0, `k` from 0 up. It multiplies by `b`'s
/// transpose, made first, so it reads along rows.
export fn mul_nt<F: Float>(
    a: &Matrix<F>,
    b: { b: &Matrix<F> | b.cols() == a.cols() },
) -> { c: Matrix<F> | c.rows() == a.rows() && c.cols() == b.rows() } with {alloc, panic} {
    let bt = b.transpose();
    mul(a, &bt)
}
