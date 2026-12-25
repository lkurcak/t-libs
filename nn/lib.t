//! Neural networks, trained by gradient descent: layers, each with its
//! forward pass and its backward one written out, and models made of
//! them as types.
//!
//! ```
//! use matrix::Matrix;
//! use nn::dense::{Linear, Relu};
//! use nn::loss::softmax_cross_entropy;
//! use nn::{Layer, Seq};
//! use rand::Rng;
//!
//! let mut rng = Rng::new(1);
//! let hidden = Seq::new(Linear::new(2, 8, &mut rng), Relu::new(8));
//! let mut net = Seq::new(hidden, Linear::new(8, 2, &mut rng));
//!
//! // A batch of two examples, a row each, and which class each is of.
//! let mut x: Matrix<f32> = Matrix::zeros(2, 2);
//! x.set(0, 0, 1.0);
//! x.set(1, 1, 1.0);
//! let labels = [0u8, 1];
//!
//! let mut losses = [0.0f32; 20];
//! for loss in losses.as_mut_slice() {
//!     let logits = net.forward(x.copy());
//!     let (now, dz) = softmax_cross_entropy(&logits, labels.as_slice());
//!     net.backward(dz); // adds up each weight's gradient
//!     net.step(0.1);    // and takes a step down it
//!     *loss = now;
//! }
//! assert(losses[19] < losses[0]);
//! ```
//!
//! A layer takes a batch, a `Matrix` of a row per example, and its
//! `inputs()` and `outputs()` say how wide a row is going in and coming
//! out. They're measures, so the contracts of `forward` and `backward`
//! say them, and `Seq::new(a, b)` asks for `b.inputs() == a.outputs()`:
//! a model whose layers don't fit is refused when it's checked, not when
//! it runs.
//!
//! T has no trait objects, so a model isn't a list of layers but a type:
//! `Seq<f32, Linear<f32>, Seq<f32, Relu<f32>, Linear<f32>>>`, each layer's code
//! called directly.
//!
//! Every value is the same to the bit on every machine, and in any
//! program that does the same operations in the same order: each sum is
//! in order (see `matrix`), and `exp` and `ln` are correctly rounded.
#![warn(implicit_panics)]

export mod conv;
export mod dense;
export mod loss;
export mod optim;

use alloc::list::List;
use core::num::{Float, checked_add};
use matrix::{Matrix, add};
use rand::Rng;

/// A layer of a network, or several in a row: what it makes of a batch,
/// and the gradient of what it was given from the gradient of what it
/// made.
export trait Layer {
    /// The type of its numbers, `f32` or `f64`.
    type Num: Float;

    /// How many values each row it takes has.
    #[measure]
    fn inputs(&self) -> usize;

    /// How many values each row it gives has.
    #[measure]
    fn outputs(&self) -> usize;

    /// What it makes of `x`, a row for each of `x`'s. It keeps what its
    /// backward pass needs of `x`.
    fn forward(
        &mut self,
        x: { x: Matrix<Self::Num> | x.cols() == self.inputs() },
    ) -> { y: Matrix<Self::Num> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// The gradient of the loss with respect to the last batch `forward`
    /// was given, from `dy`, its gradient with respect to what `forward`
    /// made of it. Adds each weight's gradient to what it has. Panics
    /// unless `dy` has as many rows as that batch.
    fn backward(
        &mut self,
        dy: { dy: Matrix<Self::Num> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<Self::Num> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// What `backward` does to the weights' gradients, without working out
    /// the gradient of what it was given: for a network's first layer,
    /// whose input is the data, which nothing learns. Panics unless `dy` has
    /// as many rows as the last batch `forward` was given.
    fn learn(&mut self, dy: { dy: Matrix<Self::Num> | dy.cols() == self.outputs() })
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters()),
    {
        let _ = self.backward(dy);
    }

    /// Takes each weight `rate` times its gradient down, `w + (-rate) *
    /// g`, and makes each gradient 0 again.
    fn step(&mut self, rate: Self::Num)
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// How many weights it has, biases among them: how many `save` adds to
    /// a list, and `load` takes.
    #[measure]
    fn parameters(&self) -> usize;

    /// Adds its weights to the end of `to`, in an order of its own, the
    /// same every time: a model's, layer after layer.
    fn save(&self, to: &mut List<Self::Num>)
    with alloc
    ensures
        to.len() == old(to.len()) + self.parameters();

    /// Makes its weights `from`, in the order `save` gives them. Its
    /// gradients stay as they were.
    fn load(&mut self, from: { w: &[Self::Num] | w.len() == self.parameters() })
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// Adds the gradients of its weights to the end of `to`, in the order
    /// `save` gives the weights, and makes each gradient 0 again, as `step`
    /// does: for an optimizer of one's own.
    fn take_gradients(&mut self, to: &mut List<Self::Num>)
    with alloc
    ensures
        to.len() == old(to.len()) + old(self.parameters()),
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());
}

/// Layer `a`, then layer `b` on what `a` made.
///
/// `b` takes rows as wide as `a` makes, which the struct keeps: a model
/// whose layers don't fit is refused where it's made. Their numbers are of
/// one type, `A`'s, which the bound on `B` says.
#[derive(Discard where A: Discard, B: Discard)]
export struct Seq<A: Layer, B: Layer<Num = A::Num>> {
    a: A,
    b: { b: B | b.inputs() == a.outputs() },
    /// How many weights both have.
    count: { n: usize | n == a.parameters() + b.parameters() },
}

impl<A: Layer, B: Layer<Num = A::Num>> Seq<A, B> {
    /// `a`, then `b`, which takes rows as wide as `a` makes. Panics if
    /// they have more weights between them than a `usize` counts, which no
    /// memory holds.
    export fn new(
        a: A,
        b: { b: B | b.inputs() == a.outputs() },
    ) -> { s: Seq<A, B> | s.inputs() == a.inputs() && s.outputs() == b.outputs() && s.parameters() == a.parameters() + b.parameters() }
    with panic
    {
        let Some(count) = checked_add(a.parameters(), b.parameters()) else {
            panic("a model with more weights than a `usize` counts");
        };
        Seq { a, b, count }
    }

    /// The first layer.
    export fn first(&self) -> &A { &self.a }

    /// The second layer.
    export fn second(&self) -> &B { &self.b }
}

impl<A: Layer, B: Layer<Num = A::Num>> Layer for Seq<A, B> {
    type Num = A::Num;

    #[measure]
    fn inputs(&self) -> usize { self.a.inputs() }

    #[measure]
    fn outputs(&self) -> usize { self.b.outputs() }

    fn forward(
        &mut self,
        x: { x: Matrix<A::Num> | x.cols() == self.inputs() },
    ) -> { y: Matrix<A::Num> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let h = self.a.forward(x);
        self.b.forward(h)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<A::Num> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<A::Num> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        let dh = self.b.backward(dy);
        self.a.backward(dh)
    }

    fn learn(&mut self, dy: { dy: Matrix<A::Num> | dy.cols() == self.outputs() })
    with {alloc, panic}
    {
        let dh = self.b.backward(dy);
        self.a.learn(dh);
    }

    fn step(&mut self, rate: A::Num) {
        self.a.step(rate);
        self.b.step(rate);
    }

    #[measure]
    fn parameters(&self) -> usize { self.count }

    fn save(&self, to: &mut List<A::Num>) with alloc {
        self.a.save(to);
        self.b.save(to);
    }

    fn load(&mut self, from: { w: &[A::Num] | w.len() == self.parameters() }) {
        let n = self.a.parameters();
        self.a.load(from.slice(0..n));
        self.b.load(from.slice(n..from.len()));
    }

    fn take_gradients(&mut self, to: &mut List<A::Num>) with alloc {
        self.a.take_gradients(to);
        self.b.take_gradients(to);
    }
}

/// `x` plus what layer `a` makes of it, as a residual network's block
/// does: `a`'s gradient flows through it, and around it unchanged.
///
/// `a` makes rows as wide as it takes, which the struct keeps.
#[derive(Discard where A: Discard)]
export struct Residual<A: Layer> { a: { a: A | a.outputs() == a.inputs() } }

impl<A: Layer> Residual<A> {
    /// `x + a(x)`, of an `a` that makes rows as wide as it takes.
    export fn new(
        a: { a: A | a.outputs() == a.inputs() },
    ) -> { r: Residual<A> | r.inputs() == a.inputs() && r.outputs() == a.inputs() } {
        Residual { a }
    }
}

impl<A: Layer> Layer for Residual<A> {
    type Num = A::Num;

    #[measure]
    fn inputs(&self) -> usize { self.a.inputs() }

    #[measure]
    fn outputs(&self) -> usize { self.a.inputs() }

    fn forward(
        &mut self,
        x: { x: Matrix<A::Num> | x.cols() == self.inputs() },
    ) -> { y: Matrix<A::Num> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let skip = x.copy();
        let mut y = self.a.forward(x);
        add(y.as_mut_slice(), skip.as_slice());
        y
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<A::Num> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<A::Num> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        let mut dx = self.a.backward(dy.copy());
        add(dx.as_mut_slice(), dy.as_slice());
        dx
    }

    fn step(&mut self, rate: A::Num) {
        self.a.step(rate);
    }

    #[measure]
    fn parameters(&self) -> usize { self.a.parameters() }

    fn save(&self, to: &mut List<A::Num>) with alloc {
        self.a.save(to);
    }

    fn load(&mut self, from: { w: &[A::Num] | w.len() == self.parameters() }) {
        self.a.load(from);
    }

    fn take_gradients(&mut self, to: &mut List<A::Num>) with alloc {
        self.a.take_gradients(to);
    }
}

/// Makes each of `s` 0.
pub fn zero<F: Float>(s: &mut [F]) with {} {
    for i in 0..s.len() {
        s[i] = 0.0;
    }
}

/// A value from `-bound` up to `bound`, each of 2^24 evenly spaced ones
/// as likely: `(2u - 1) * bound`, where `u` is the top 24 bits of the
/// next number over 2^24. `2u - 1` is exact, so it's one rounding, the
/// same in every language.
export fn uniform<F: Float>(rng: &mut Rng, bound: F) -> F {
    let u = F::nearest(rng.u64() >> 40) * F::nearest_f64(5.9604644775390625e-8);
    (u + u - 1.0) * bound
}

/// The bound of the values a layer's weights start from, as PyTorch's
/// layers draw them: `1 / sqrt(fan_in)`, where `fan_in` is how many
/// inputs each output adds up.
export fn bound<F: Float>(fan_in: usize) -> F { 1.0 / F::nearest(fan_in).sqrt() }

/// The bound of the values a layer's weights start from, as Kaiming He's
/// for a layer whose output goes through a ReLU: `sqrt(6 / fan_in)`, the
/// division then the root, each rounded. Uniform within it, the weights'
/// variance is `2 / fan_in`.
export fn he<F: Float>(fan_in: usize) -> F { (6.0 / F::nearest(fan_in)).sqrt() }
