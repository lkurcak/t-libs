//! Dense layers: `Linear`, every output a weighted sum of every input,
//! and `Relu`, which keeps what's positive.

use alloc::list::List;
use core::num::{Float, checked_add};
use matrix::{Matrix, axpy, mul, mul_nt, mul_tn_add};
use rand::Rng;

use crate::{Layer, bound, uniform, zero};

/// `y = x w + b`: `w` is `inputs` by `outputs`, and `b` adds to each row.
#[derive(Discard where F: Discard)]
export struct Linear<F> {
    w: Matrix<F>,
    b: { b: List<F> | b.len() == w.cols() },
    dw: { d: Matrix<F> | d.rows() == w.rows() && d.cols() == w.cols() },
    db: { d: List<F> | d.len() == w.cols() },
    /// The last batch `forward` was given.
    x: { x: Matrix<F> | x.cols() == w.rows() },
    /// How many weights it has, biases among them.
    count: { n: usize | n == w.rows() * w.cols() + w.cols() },
}

impl<F: Float> Linear<F> {
    /// A layer from `inputs` to `outputs`, its weights and then its biases
    /// drawn from `uniform` in turn, row by row, within `bound(inputs)`.
    export fn new(
        inputs: usize,
        outputs: usize,
        rng: &mut Rng,
    ) -> { l: Linear<F> | l.inputs() == inputs && l.outputs() == outputs } with {alloc, panic} {
        let r = bound(inputs);
        let mut w = Matrix::zeros(inputs, outputs);
        let ws = w.as_mut_slice();
        for i in 0..ws.len() {
            ws[i] = uniform(rng, r);
        }
        let mut b = List::filled(outputs, 0.0);
        for j in 0..outputs {
            b[j] = uniform(rng, r);
        }
        let Some(count) = checked_add(inputs * outputs, outputs) else {
            panic("a layer with more weights than a `usize` counts");
        };
        Linear {
            count,
            dw: Matrix::zeros(inputs, outputs),
            db: List::filled(outputs, 0.0),
            x: Matrix::zeros(0, inputs),
            w,
            b,
        }
    }

    /// Its weights, `inputs` by `outputs`.
    export fn weights(
        &self,
    ) -> { w: &Matrix<F> | w.rows() == self.inputs() && w.cols() == self.outputs() } { &self.w }

    /// Its biases, one for each output.
    export fn biases(&self) -> { b: &[F] | b.len() == self.outputs() } { self.b.as_slice() }

    /// Its weights, to change.
    export fn weights_mut(&mut self) -> &mut [F] { self.w.as_mut_slice() }

    /// Its biases, to change.
    export fn biases_mut(&mut self) -> &mut [F] { self.b.as_mut_slice() }

    /// The gradients added up since the last `step`, of the weights and of
    /// the biases.
    export fn gradients(&self) -> (&Matrix<F>, &[F]) { (&self.dw, self.db.as_slice()) }
}

impl<F: Float> Layer for Linear<F> {
    type Num = F;

    #[measure]
    fn inputs(&self) -> usize { self.w.rows() }

    #[measure]
    fn outputs(&self) -> usize { self.w.cols() }

    fn forward(
        &mut self,
        x: { x: Matrix<F> | x.cols() == self.inputs() },
    ) -> { y: Matrix<F> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let mut y = mul(&x, &self.w);
        y.add_row(self.b.as_slice());
        self.x = x;
        y
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<F> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<F> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        if dy.rows() != self.x.rows() {
            panic("`backward` given a batch of another size than `forward` was");
        }
        mul_tn_add(&self.x, &dy, &mut self.dw);
        dy.sum_rows(self.db.as_mut_slice());
        mul_nt(&dy, &self.w)
    }

    fn learn(&mut self, dy: { dy: Matrix<F> | dy.cols() == self.outputs() }) with {alloc, panic} {
        if dy.rows() != self.x.rows() {
            panic("`learn` given a batch of another size than `forward` was");
        }
        mul_tn_add(&self.x, &dy, &mut self.dw);
        dy.sum_rows(self.db.as_mut_slice());
    }

    fn step(&mut self, rate: F) {
        let down = -rate;
        axpy(self.w.as_mut_slice(), down, self.dw.as_slice());
        axpy(self.b.as_mut_slice(), down, self.db.as_slice());
        zero(self.dw.as_mut_slice());
        zero(self.db.as_mut_slice());
    }

    /// Its weights row by row, then its biases.
    #[measure]
    fn parameters(&self) -> usize { self.count }

    fn save(&self, to: &mut List<F>) with alloc {
        to.extend_from_slice(self.w.as_slice());
        to.extend_from_slice(self.b.as_slice());
    }

    fn load(&mut self, from: { w: &[F] | w.len() == self.parameters() }) {
        let n = self.w.rows() * self.w.cols();
        self.w.as_mut_slice().copy_from_slice(from.slice(0..n));
        self.b.as_mut_slice().copy_from_slice(from.slice(n..from.len()));
    }

    fn take_gradients(&mut self, to: &mut List<F>) with alloc {
        to.extend_from_slice(self.dw.as_slice());
        to.extend_from_slice(self.db.as_slice());
        zero(self.dw.as_mut_slice());
        zero(self.db.as_mut_slice());
    }
}

/// `y = max(x, 0)`, element by element: `x` where it's more than 0, and 0
/// elsewhere, a NaN included. Its gradient is `dy` where `x` was more than
/// 0, and 0 elsewhere.
#[derive(Discard)]
export struct Relu<F> {
    width: usize,
    /// Where the last batch `forward` was given was more than 0, row by
    /// row.
    on: List<bool>,
}

impl<F: Float> Relu<F> {
    /// A layer of rows `width` wide.
    export fn new(width: usize) -> { r: Relu<F> | r.inputs() == width && r.outputs() == width } {
        Relu { width, on: List::new() }
    }
}

impl<F: Float> Layer for Relu<F> {
    type Num = F;

    #[measure]
    fn inputs(&self) -> usize { self.width }

    #[measure]
    fn outputs(&self) -> usize { self.width }

    fn forward(
        &mut self,
        x: { x: Matrix<F> | x.cols() == self.inputs() },
    ) -> { y: Matrix<F> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let mut y = x;
        let s = y.as_mut_slice();
        if self.on.len() != s.len() {
            self.on = List::filled(s.len(), false);
        }
        let on = self.on.as_mut_slice();
        if on.len() != s.len() {
            panic("a list of another length than it was made");
        }
        for i in 0..s.len() {
            on[i] = s[i] > 0.0;
            if !on[i] {
                s[i] = 0.0;
            }
        }
        y
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<F> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<F> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        let mut dx = dy;
        let s = dx.as_mut_slice();
        if s.len() != self.on.len() {
            panic("`backward` given a batch of another size than `forward` was");
        }
        for i in 0..s.len() {
            if !self.on[i] {
                s[i] = 0.0;
            }
        }
        dx
    }

    fn learn(&mut self, _dy: { dy: Matrix<F> | dy.cols() == self.outputs() }) with {alloc, panic} {}

    fn step(&mut self, _rate: F) {}

    #[measure]
    fn parameters(&self) -> usize { 0 }

    fn save(&self, _to: &mut List<F>) with alloc {}

    fn load(&mut self, _from: { w: &[F] | w.len() == self.parameters() }) {}

    fn take_gradients(&mut self, _to: &mut List<F>) with alloc {}
}
