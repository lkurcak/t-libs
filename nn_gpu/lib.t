//! `nn`'s networks on an NVIDIA GPU, through `cuda`: the same layers,
//! whose every value is the same to the bit as `nn`'s on the CPU, worked
//! out by kernels written in T (docs/114-kernels.md of t-lang), each sum in
//! the order `nn` adds it.
//!
//! ```
//! use core::io::Error as IoError;
//! use cuda::{Context, Device, Error};
//! use nn_gpu::dense::{Linear, Relu};
//! use nn_gpu::loss::softmax_cross_entropy;
//! use nn_gpu::{Gpu, Labels, Layer, Matrix, Seq};
//! use rand::Rng;
//! use std::Os;
//!
//! /// Learns once from two examples of two numbers, and gives the loss.
//! fn learn(
//!     batch: { m: &matrix::Matrix<f32> | m.cols() == 2 },
//!     labels: { l: &[u8] | l.len() == batch.rows() },
//! ) -> Result<f32, Error> {
//!     let ctx = Context::new(Device::get(0)?)?;
//!     let module = nn_gpu::kernels(&ctx)?;
//!     let gpu = Gpu::new(&ctx, &module)?;
//!     let mut rng = Rng::new(1); // the same weights as `nn`'s
//!     let hidden = Seq::new(Linear::new(&gpu, 2, 8, &mut rng)?, Relu::new(&gpu, 8)?);
//!     let mut net = Seq::new(hidden, Linear::new(&gpu, 8, 2, &mut rng)?);
//!     let x = Matrix::from_host(&gpu, batch)?;
//!     let y = Labels::new(&gpu, labels, 2)?;
//!     let logits = net.forward(x)?;
//!     let (loss, dz) = softmax_cross_entropy(&logits, &y)?;
//!     net.learn(dz)?; // each weight's gradient
//!     net.step(0.1)?; // and a step down it
//!     loss.value()    // waits for the GPU
//! }
//!
//! fn main(os: Os) -> Result<(), IoError> {
//!     let mut out = os.stdout;
//!     match learn(&matrix::Matrix::filled(2, 2, 1.0), &[0, 1]) {
//!         Ok(loss) => out.line(&loss),
//!         Err(e) => out.line(&f"no GPU: {e}"),
//!     }
//! }
//! ```
//!
//! A matrix of this package's is in the GPU's memory, and an operation on
//! one launches a kernel and returns once it's queued: what reads a value
//! back to the host, `Matrix::to_host` or `Loss::value`, waits for it.
//!
//! Its numbers are `f32`s, as a kernel isn't generic in its element type.
//! Every element of a product is its own thread's, which adds its terms in
//! order, as `matrix` does, from 0 up, and so is every other sum: a
//! convolution's gradients are each image's, a thread each, then the
//! images' added in order, as `nn` adds them. So a network trained here,
//! from `nn`'s weights, on the same batches, gives `nn`'s bits, but for a
//! NaN's.
#![warn(implicit_panics)]

export mod conv;
export mod dense;
export mod loss;

use alloc::list::List;
use core::num::{checked_add, checked_mul};
use cuda::{Arg, Buffer, Context, Error, Function, Module};

/// The kernels of this package, in `ctx`, for `Gpu::new`.
export fn kernels(ctx: &Context) -> Result<Module<'_>, Error> {
    Module::load(ctx, core::gpu::ptx())
}

/// A GPU's context and this package's kernels in it: what every matrix and
/// layer of the package is on.
#[derive(Discard)]
export struct Gpu<'g> {
    pub ctx: &'g Context,
    pub add: Function<'g>,
    pub step: Function<'g>,
    pub add_rows: Function<'g>,
    pub select: Function<'g>,
    pub select_labels: Function<'g>,
    pub linear: Function<'g>,
    pub mul_tn_add: Function<'g>,
    pub mul_nt: Function<'g>,
    pub relu: Function<'g>,
    pub relu_back: Function<'g>,
    pub patches: Function<'g>,
    pub conv: Function<'g>,
    pub dots: Function<'g>,
    pub sums: Function<'g>,
    pub conv_back: Function<'g>,
    pub pool: Function<'g>,
    pub pool_back: Function<'g>,
    pub mean: Function<'g>,
    pub mean_back: Function<'g>,
    pub ce_rows: Function<'g>,
    pub ce_grad: Function<'g>,
    pub total: Function<'g>,
}

impl<'g> Gpu<'g> {
    /// This package's kernels, of `module`, `kernels(ctx)`.
    export fn new(ctx: &'g Context, module: &'g Module<'g>) -> Result<Gpu<'g>, Error> with alloc {
        Ok(Gpu {
            ctx,
            add: module.function(c"add")?,
            step: module.function(c"step")?,
            add_rows: module.function(c"add_rows")?,
            select: module.function(c"select")?,
            select_labels: module.function(c"select_labels")?,
            linear: module.function(c"linear")?,
            mul_tn_add: module.function(c"mul_tn_add")?,
            mul_nt: module.function(c"mul_nt")?,
            relu: module.function(c"relu")?,
            relu_back: module.function(c"relu_back")?,
            patches: module.function(c"patches")?,
            conv: module.function(c"conv")?,
            dots: module.function(c"dots")?,
            sums: module.function(c"sums")?,
            conv_back: module.function(c"conv_back")?,
            pool: module.function(c"pool")?,
            pool_back: module.function(c"pool_back")?,
            mean: module.function(c"mean")?,
            mean_back: module.function(c"mean_back")?,
            ce_rows: module.function(c"ce_rows")?,
            ce_grad: module.function(c"ce_grad")?,
            total: module.function(c"total")?,
        })
    }

    /// Waits for everything launched to end.
    export fn synchronize(&self) -> Result<(), Error> { self.ctx.synchronize() }
}

/// What has rows and columns: a matrix, a batch of a row an example.
export trait Shaped {
    /// How many rows it has.
    #[measure]
    fn rows(&self) -> usize;

    /// How many columns it has.
    #[measure]
    fn cols(&self) -> usize;
}

/// `rows` by `cols` `f32`s in a GPU's memory, row by row, as
/// `matrix::Matrix` lays them out.
#[derive(Discard)]
export struct Matrix<'g> {
    rows: usize,
    cols: usize,
    data: { d: Buffer<'g, f32> | d.len() == rows * cols },
    gpu: &'g Gpu<'g>,
}

impl<'g> Shaped for Matrix<'g> {
    #[measure]
    fn rows(&self) -> usize { self.rows }

    #[measure]
    fn cols(&self) -> usize { self.cols }
}

/// `rows * cols`. Panics if that's more than a `usize` counts, which no
/// memory holds.
fn elements(rows: usize, cols: usize) -> { n: usize | n == rows * cols } with panic {
    match checked_mul(rows, cols) {
        Some(n) => n,
        None => panic("a matrix with more elements than a `usize` counts"),
    }
}

impl<'g> Matrix<'g> {
    /// `rows` by `cols` zeros. Panics if that's more elements than a
    /// `usize` counts.
    export fn zeros(
        gpu: &'g Gpu<'g>,
        rows: usize,
        cols: usize,
    ) -> Result<{ m: Matrix<'g> | m.rows() == rows && m.cols() == cols }, Error> with panic {
        let n = elements(rows, cols);
        let data = Buffer::zeros(gpu.ctx, n)?;
        Ok(Matrix { rows, cols, data, gpu })
    }

    /// A copy of `m`, in the GPU's memory.
    export fn from_host(
        gpu: &'g Gpu<'g>,
        m: &matrix::Matrix<f32>,
    ) -> Result<{ g: Matrix<'g> | g.rows() == m.rows() && g.cols() == m.cols() }, Error> {
        let data = Buffer::from_slice(gpu.ctx, m.as_slice())?;
        Ok(Matrix { rows: m.rows(), cols: m.cols(), data, gpu })
    }

    /// A copy of it in the host's memory, once what's launched before has
    /// ended.
    export fn to_host(
        &self,
    ) -> Result<
        { m: matrix::Matrix<f32> | m.rows() == self.rows() && m.cols() == self.cols() },
        Error,
    > with {alloc, panic} {
        let mut m = matrix::Matrix::zeros(self.rows, self.cols);
        self.data.copy_to(m.as_mut_slice())?;
        Ok(m)
    }

    /// Its values, row by row, put in `to`, as many as it has, once what's
    /// launched before has ended.
    export fn copy_to(
        &self,
        to: { t: &mut [f32] | t.len() == self.rows() * self.cols() },
    ) -> Result<(), Error> { self.data.copy_to(to) }

    /// Makes its values `from`'s, row by row.
    export fn copy_from(
        &mut self,
        from: { f: &[f32] | f.len() == self.rows() * self.cols() },
    ) -> Result<(), Error>
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    { self.data.copy_from(from) }

    /// The same matrix again, copied on the GPU.
    export fn copy(
        &self,
    ) -> Result<{ m: Matrix<'g> | m.rows() == self.rows() && m.cols() == self.cols() }, Error> {
        let data = self.data.copy()?;
        Ok(Matrix { rows: self.rows, cols: self.cols, data, gpu: self.gpu })
    }

    /// Adds `x` to it, element by element.
    export fn add(
        &mut self,
        x: { x: &Matrix<'g> | x.rows() == self.rows() && x.cols() == self.cols() },
    ) -> Result<(), Error>
    with alloc
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    {
        let n = self.data.len();
        self.gpu.add.run(n, &[self.data.write(), x.data.read()])
    }

    /// The rows `which[from]` to `which[to - 1]` of it, in that order. Each
    /// of `which` must be one of its rows; a row whose isn't stays 0.
    export fn select(
        &self,
        which: &Buffer<'g, u32>,
        from: { f: usize | f <= which.len() },
        to: { t: usize | t >= from && t <= which.len() },
    ) -> Result<{ m: Matrix<'g> | m.rows() == to - from && m.cols() == self.cols() }, Error>
    with {alloc, panic}
    {
        let mut m = Matrix::zeros(self.gpu, to - from, self.cols)?;
        let (start, cols) = (dim(from), dim(self.cols));
        let n = m.data.len();
        self.gpu.select.run(
            n,
            &[m.data.write(), self.data.read(), which.read(), Arg::of(&start), Arg::of(&cols)],
        )?;
        Ok(m)
    }

    /// Its buffer, to read.
    pub fn read(&self) -> Arg<'_> { self.data.read() }

    /// Its buffer, to write.
    pub fn write(&mut self) -> Arg<'_>
    ensures
        self.rows() == old(self.rows()) && self.cols() == old(self.cols()),
    { self.data.write() }

    /// How many values it has.
    pub fn len(&self) -> { n: usize | n == self.rows() * self.cols() } { self.data.len() }

    /// The GPU it's on.
    pub fn gpu(&self) -> &'g Gpu<'g> { self.gpu }
}

/// `n`, as a kernel takes a size: a `u32`. Panics if it's more, which is
/// more than a kernel's thread indices count.
pub fn dim(n: usize) -> u32 with panic {
    if n > 4294967295 {
        panic("a size of more than 2^32 - 1 for a kernel");
    }
    n as u32
}

/// A label for each row of a batch, each one of `classes` columns.
#[derive(Discard)]
export struct Labels<'g> { data: Buffer<'g, u8>, classes: usize }

impl<'g> Labels<'g> {
    /// `labels`, each less than `classes`, in the GPU's memory. Panics if
    /// one isn't.
    export fn new(
        gpu: &'g Gpu<'g>,
        labels: &[u8],
        classes: usize,
    ) -> Result<{ l: Labels<'g> | l.len() == labels.len() && l.classes() == classes }, Error>
    with panic
    {
        for i in 0..labels.len() {
            if labels[i] as usize >= classes {
                panic("a label that isn't one of the outputs");
            }
        }
        let data = Buffer::from_slice(gpu.ctx, labels)?;
        Ok(Labels { data, classes })
    }

    /// How many there are.
    #[measure]
    export fn len(&self) -> usize { self.data.len() }

    /// How many classes each is one of.
    #[measure]
    export fn classes(&self) -> usize { self.classes }

    /// The labels `which[from]` to `which[to - 1]`, in that order.
    export fn select(
        &self,
        gpu: &'g Gpu<'g>,
        which: &Buffer<'g, u32>,
        from: { f: usize | f <= which.len() },
        to: { t: usize | t >= from && t <= which.len() },
    ) -> Result<{ l: Labels<'g> | l.len() == to - from && l.classes() == self.classes() }, Error>
    with {alloc, panic}
    {
        let mut data: Buffer<'g, u8> = Buffer::zeros(gpu.ctx, to - from)?;
        let start = dim(from);
        let n = data.len();
        gpu.select_labels.run(n, &[data.write(), self.data.read(), which.read(), Arg::of(&start)])?;
        Ok(Labels { data, classes: self.classes })
    }

    /// Its buffer, to read.
    pub fn read(&self) -> Arg<'_> { self.data.read() }
}

/// A list of rows, as `Matrix::select` takes them, in the GPU's memory.
export fn rows<'g>(
    gpu: &'g Gpu<'g>,
    which: &[u32],
) -> Result<{ b: Buffer<'g, u32> | b.len() == which.len() }, Error> {
    Buffer::from_slice(gpu.ctx, which)
}

/// A layer of a network on a GPU, or several in a row, as `nn::Layer` is
/// on the CPU: what it makes of a batch, a matrix of a row an example, and
/// the gradient of what it was given from the gradient of what it made.
/// Each method queues kernels and returns: `Err` if CUDA refuses, which
/// may also say a kernel launched before failed.
export trait Layer {
    /// The matrices it takes and makes, `Matrix<'g>` of the GPU it's on.
    type Batch: Shaped + Discard;

    /// How many values each row it takes has.
    #[measure]
    fn inputs(&self) -> usize;

    /// How many values each row it gives has.
    #[measure]
    fn outputs(&self) -> usize;

    /// How many weights it has, biases among them.
    #[measure]
    fn parameters(&self) -> usize;

    /// What it makes of `x`, a row for each of `x`'s. It keeps what its
    /// backward pass needs of `x`.
    fn forward(
        &mut self,
        x: { x: Self::Batch | x.cols() == self.inputs() },
    ) -> Result<{ y: Self::Batch | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// The gradient of the loss with respect to the last batch `forward`
    /// was given, from `dy`'s. Adds each weight's gradient to what it has.
    /// Panics unless `dy` has as many rows as that batch.
    fn backward(
        &mut self,
        dy: { dy: Self::Batch | dy.cols() == self.outputs() },
    ) -> Result<
        { dx: Self::Batch | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) },
        Error,
    >
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// What `backward` does to the weights' gradients, without working out
    /// the gradient of what it was given, as `nn::Layer::learn`.
    fn learn(&mut self, dy: { dy: Self::Batch | dy.cols() == self.outputs() }) -> Result<(), Error>
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters()),
    {
        let _ = self.backward(dy)?;
        Ok(())
    }

    /// Takes each weight `rate` times its gradient down, `w + (-rate) *
    /// g`, and makes each gradient 0 again.
    fn step(&mut self, rate: f32) -> Result<(), Error>
    with alloc
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());

    /// Adds its weights to the end of `to`, in `nn`'s order: a model's,
    /// layer after layer. Waits for what's launched before.
    fn save(&self, to: &mut List<f32>) -> Result<(), Error> with {alloc, panic};

    /// Makes its weights `from`, in the order `save` gives them.
    fn load(&mut self, from: { w: &[f32] | w.len() == self.parameters() }) -> Result<(), Error>
    with panic
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters());
}

/// Layer `a`, then layer `b` on what `a` made, as `nn::Seq`.
#[derive(Discard where A: Discard, B: Discard)]
export struct Seq<A: Layer, B: Layer<Batch = A::Batch>> {
    a: A,
    b: { b: B | b.inputs() == a.outputs() },
    /// How many weights both have.
    count: { n: usize | n == a.parameters() + b.parameters() },
}

impl<A: Layer, B: Layer<Batch = A::Batch>> Seq<A, B> {
    /// `a`, then `b`, which takes rows as wide as `a` makes. Panics if
    /// they have more weights between them than a `usize` counts.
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
}

impl<A: Layer, B: Layer<Batch = A::Batch>> Layer for Seq<A, B> {
    type Batch = A::Batch;

    #[measure]
    fn inputs(&self) -> usize { self.a.inputs() }

    #[measure]
    fn outputs(&self) -> usize { self.b.outputs() }

    #[measure]
    fn parameters(&self) -> usize { self.count }

    fn forward(
        &mut self,
        x: { x: A::Batch | x.cols() == self.inputs() },
    ) -> Result<{ y: A::Batch | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let h = self.a.forward(x)?;
        self.b.forward(h)
    }

    fn backward(
        &mut self,
        dy: { dy: A::Batch | dy.cols() == self.outputs() },
    ) -> Result<{ dx: A::Batch | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }, Error>
    with {alloc, panic}
    {
        let dh = self.b.backward(dy)?;
        self.a.backward(dh)
    }

    fn learn(&mut self, dy: { dy: A::Batch | dy.cols() == self.outputs() }) -> Result<(), Error>
    with {alloc, panic}
    {
        let dh = self.b.backward(dy)?;
        self.a.learn(dh)
    }

    fn step(&mut self, rate: f32) -> Result<(), Error> with alloc {
        self.a.step(rate)?;
        self.b.step(rate)
    }

    fn save(&self, to: &mut List<f32>) -> Result<(), Error> with {alloc, panic} {
        self.a.save(to)?;
        self.b.save(to)
    }

    fn load(&mut self, from: { w: &[f32] | w.len() == self.parameters() }) -> Result<(), Error>
    with panic
    {
        let n = self.a.parameters();
        self.a.load(from.slice(0..n))?;
        self.b.load(from.slice(n..from.len()))
    }
}

/// `x` plus what layer `a` makes of it, as `nn::Residual`.
#[derive(Discard where A: Discard)]
export struct Residual<'g, A: Layer<Batch = Matrix<'g>>> { a: { a: A | a.outputs() == a.inputs() } }

impl<'g, A: Layer<Batch = Matrix<'g>>> Residual<'g, A> {
    /// `x + a(x)`, of an `a` that makes rows as wide as it takes.
    export fn new(
        a: { a: A | a.outputs() == a.inputs() },
    ) -> { r: Residual<'g, A> | r.inputs() == a.inputs() && r.outputs() == a.inputs() && r.parameters() == a.parameters() } {
        Residual { a }
    }
}

impl<'g, A: Layer<Batch = Matrix<'g>>> Layer for Residual<'g, A> {
    type Batch = Matrix<'g>;

    #[measure]
    fn inputs(&self) -> usize { self.a.inputs() }

    #[measure]
    fn outputs(&self) -> usize { self.a.inputs() }

    #[measure]
    fn parameters(&self) -> usize { self.a.parameters() }

    fn forward(
        &mut self,
        x: { x: Matrix<'g> | x.cols() == self.inputs() },
    ) -> Result<{ y: Matrix<'g> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let skip = x.copy()?;
        let mut y = self.a.forward(x)?;
        y.add(&skip)?;
        Ok(y)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<'g> | dy.cols() == self.outputs() },
    ) -> Result<
        { dx: Matrix<'g> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) },
        Error,
    > with {alloc, panic} {
        let mut dx = self.a.backward(dy.copy()?)?;
        dx.add(&dy)?;
        Ok(dx)
    }

    fn step(&mut self, rate: f32) -> Result<(), Error> with alloc { self.a.step(rate) }

    fn save(&self, to: &mut List<f32>) -> Result<(), Error> with {alloc, panic} { self.a.save(to) }

    fn load(&mut self, from: { w: &[f32] | w.len() == self.parameters() }) -> Result<(), Error>
    with panic
    { self.a.load(from) }
}

/// Takes `w` `rate` times `g` down, `w + (-rate) * g`, and makes `g` 0, as
/// `nn`'s layers step.
pub fn descend<'g>(
    gpu: &'g Gpu<'g>,
    w: &mut Matrix<'g>,
    g: { g: &mut Matrix<'g> | g.rows() == w.rows() && g.cols() == w.cols() },
    rate: f32,
) -> Result<(), Error>
with alloc
ensures
    w.rows() == old(w.rows())
        && w.cols() == old(w.cols())
        && g.rows() == old(g.rows())
        && g.cols() == old(g.cols()),
{
    let down = -rate;
    let n = w.len();
    gpu.step.run(n, &[w.write(), g.write(), Arg::of(&down)])
}

/// Adds `t`'s rows to `acc`, in order, row 0 first, as `nn` adds a batch's:
/// `acc[j] = acc[j] + t[0][j] + t[1][j] + ...`, `acc` as many as a row.
pub fn accumulate<'g>(
    gpu: &'g Gpu<'g>,
    acc: &mut Matrix<'g>,
    t: { t: &Matrix<'g> | t.cols() == acc.rows() * acc.cols() },
) -> Result<(), Error>
with {alloc, panic}
ensures
    acc.rows() == old(acc.rows()) && acc.cols() == old(acc.cols()),
{
    let (rows, cols) = (dim(t.rows()), dim(t.cols()));
    let n = acc.len();
    gpu.add_rows.run(n, &[acc.write(), t.read(), Arg::of(&rows), Arg::of(&cols)])
}

/// `i`, a thread's index, as `(i / n, i % n)`; or `None` if it's past what a
/// `u32` counts, or `n` is 0.
pub fn split(i: usize, n: u32) -> Option<(u32, u32)> with {} {
    if n == 0 || i > 4294967295 {
        return None;
    }
    let j = i as u32;
    Some((j / n, j % n))
}

/// `a * b + c`, or `None` past a `u64`.
pub fn at(a: u64, b: u64, c: u64) -> Option<u64> with {} { checked_add(checked_mul(a, b)?, c) }

/// `s[i]`, or `None` past its end.
pub fn get(s: &[f32], i: u64) -> Option<f32> with {} {
    if i >= s.len() as u64 {
        return None;
    }
    Some(s[i as usize])
}

/// `y = y + x`.
#[kernel]
fn add(_: usize, y: &mut f32, x: &f32) with {} {
    *y = *y + *x;
}

/// `w = w + down * g`, then `g = 0`.
#[kernel]
fn step(_: usize, w: &mut f32, g: &mut f32, down: f32) with {} {
    *w = *w + down * *g;
    *g = 0.0;
}

/// `acc = acc + t[0][i] + t[1][i] + ...`, `t` `rows` by `cols`.
#[kernel]
fn add_rows(i: usize, acc: &mut f32, t: &[f32], rows: u32, cols: u32) with {} {
    let mut s = *acc;
    let mut at = i as u64;
    for _ in 0..rows {
        let Some(v) = get(t, at) else {
            return;
        };
        s = s + v;
        let Some(next) = checked_add(at, cols as u64) else {
            return;
        };
        at = next;
    }
    *acc = s;
}

/// Element `i` of rows `which[start..]` of `x`, `cols` wide.
#[kernel]
fn select(i: usize, y: &mut f32, x: &[f32], which: &[u32], start: u32, cols: u32) with {} {
    let Some((r, c)) = split(i, cols) else {
        return;
    };
    let w = start as u64 + r as u64;
    if w >= which.len() as u64 {
        return;
    }
    let Some(from) = at(which[w as usize] as u64, cols as u64, c as u64) else {
        return;
    };
    if let Some(v) = get(x, from) {
        *y = v;
    }
}

/// Label `which[start + i]` of `x`.
#[kernel]
fn select_labels(i: usize, y: &mut u8, x: &[u8], which: &[u32], start: u32) with {} {
    let Some(w) = checked_add(start as u64, i as u64) else {
        return;
    };
    if w >= which.len() as u64 {
        return;
    }
    let from = which[w as usize] as usize;
    if from < x.len() {
        *y = x[from];
    }
}
