//! Neural networks, trained by gradient descent: layers, each with its
//! forward pass and its backward one written out, and models made of
//! them as types.
//!
//! ```text
//! let mut rng = Rng::new(1);
//! let mut net = Seq::new(Linear::new(784, 128, &mut rng), Seq::new(Relu::new(128), Linear::new(128, 10, &mut rng)));
//! let logits = net.forward(x);                       // x: a batch, a row each, 784 wide
//! let (loss, dz) = softmax_cross_entropy(&logits, labels);
//! net.backward(dz);                                  // adds up each weight's gradient
//! net.step(0.1);                                     // and takes a step down it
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

use core::num::Float;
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
        self.inputs() == old(self.inputs()) && self.outputs() == old(self.outputs());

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
        self.inputs() == old(self.inputs()) && self.outputs() == old(self.outputs());

    /// What `backward` does to the weights' gradients, without working out
    /// the gradient of what it was given: for a network's first layer,
    /// whose input is the data, which nothing learns. Panics unless `dy` has
    /// as many rows as the last batch `forward` was given.
    fn learn(&mut self, dy: { dy: Matrix<Self::Num> | dy.cols() == self.outputs() })
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs()) && self.outputs() == old(self.outputs()),
    {
        let _ = self.backward(dy);
    }

    /// Takes each weight `rate` times its gradient down, `w + (-rate) *
    /// g`, and makes each gradient 0 again.
    fn step(&mut self, rate: Self::Num)
    ensures
        self.inputs() == old(self.inputs()) && self.outputs() == old(self.outputs());
}

/// Layer `a`, then layer `b` on what `a` made.
///
/// `new` asks for `b.inputs() == a.outputs()`, so a model whose layers
/// don't fit is refused where it's made. The struct doesn't keep that as
/// its fields' refinement, as T can't yet lend `b` to its own `forward`
/// under it, so `forward` and `backward` compare the widths again, which
/// never fails.
#[derive(Discard where A: Discard, B: Discard)]
export struct Seq<F: Float, A: Layer<Num = F>, B: Layer<Num = F>> { a: A, b: B }

impl<F: Float, A: Layer<Num = F>, B: Layer<Num = F>> Seq<F, A, B> {
    /// `a`, then `b`, which takes rows as wide as `a` makes.
    export fn new(
        a: A,
        b: { b: B | b.inputs() == a.outputs() },
    ) -> { s: Seq<F, A, B> | s.inputs() == a.inputs() && s.outputs() == b.outputs() } {
        Seq { a, b }
    }

    /// The first layer.
    export fn first(&self) -> &A { &self.a }

    /// The second layer.
    export fn second(&self) -> &B { &self.b }
}

impl<F: Float, A: Layer<Num = F>, B: Layer<Num = F>> Layer for Seq<F, A, B> {
    type Num = F;

    #[measure]
    fn inputs(&self) -> usize { self.a.inputs() }

    #[measure]
    fn outputs(&self) -> usize { self.b.outputs() }

    fn forward(
        &mut self,
        x: { x: Matrix<F> | x.cols() == self.inputs() },
    ) -> { y: Matrix<F> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let h = self.a.forward(x);
        if h.cols() != self.b.inputs() {
            panic("a `Seq` whose layers don't fit");
        }
        self.b.forward(h)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<F> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<F> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        let dh = self.b.backward(dy);
        if dh.cols() != self.a.outputs() {
            panic("a `Seq` whose layers don't fit");
        }
        self.a.backward(dh)
    }

    fn learn(&mut self, dy: { dy: Matrix<F> | dy.cols() == self.outputs() }) with {alloc, panic} {
        let dh = self.b.backward(dy);
        if dh.cols() != self.a.outputs() {
            panic("a `Seq` whose layers don't fit");
        }
        self.a.learn(dh);
    }

    fn step(&mut self, rate: F) {
        self.a.step(rate);
        self.b.step(rate);
    }
}

/// `x` plus what layer `a` makes of it, as a residual network's block
/// does: `a`'s gradient flows through it, and around it unchanged.
///
/// `new` asks for an `a` as wide out as in, which the struct doesn't keep
/// as a refinement, as `Seq` doesn't.
#[derive(Discard where A: Discard)]
export struct Residual<A: Layer> { a: A }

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
        if y.cols() != skip.cols() {
            panic("a `Residual` of a layer that changes the width");
        }
        add(y.as_mut_slice(), skip.as_slice());
        y
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<A::Num> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<A::Num> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        if self.a.outputs() != self.a.inputs() {
            panic("a `Residual` of a layer that changes the width");
        }
        let mut dx = self.a.backward(dy.copy());
        add(dx.as_mut_slice(), dy.as_slice());
        dx
    }

    fn step(&mut self, rate: A::Num) {
        self.a.step(rate);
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
