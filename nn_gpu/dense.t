//! Dense layers on a GPU: `Linear` and `Relu`, as `nn::dense`'s.

use alloc::list::List;
use core::num::{checked_add, checked_mul};
use cuda::{Arg, Buffer, Error};
use nn::Layer as _;
use rand::Rng;

use crate::{Gpu, Layer, Matrix, Shaped, accumulate, descend, dim, split};

/// `y = x w + b`, as `nn::dense::Linear`: `w` is `inputs` by `outputs`, and
/// `b` adds to each row.
#[derive(Discard)]
export struct Linear<'g> {
    gpu: &'g Gpu<'g>,
    w: Matrix<'g>,
    b: { b: Matrix<'g> | b.rows() == 1 && b.cols() == w.cols() },
    dw: { d: Matrix<'g> | d.rows() == w.rows() && d.cols() == w.cols() },
    db: { d: Matrix<'g> | d.rows() == 1 && d.cols() == w.cols() },
    /// The last batch `forward` was given.
    x: { x: Matrix<'g> | x.cols() == w.rows() },
    /// How many weights it has, biases among them.
    count: { n: usize | n == w.rows() * w.cols() + w.cols() },
}

impl<'g> Linear<'g> {
    /// A layer from `inputs` to `outputs`, its weights drawn as
    /// `nn::dense::Linear::new` draws them, the same from the same `rng`.
    export fn new(
        gpu: &'g Gpu<'g>,
        inputs: usize,
        outputs: usize,
        rng: &mut Rng,
    ) -> Result<{ l: Linear<'g> | l.inputs() == inputs && l.outputs() == outputs }, Error>
    with {alloc, panic}
    {
        let cpu: nn::dense::Linear<f32> = nn::dense::Linear::new(inputs, outputs, rng);
        Linear::of(gpu, &cpu)
    }

    /// A copy of `cpu`'s weights and biases, on the GPU.
    export fn of(
        gpu: &'g Gpu<'g>,
        cpu: &nn::dense::Linear<f32>,
    ) -> Result<
        { l: Linear<'g> | l.inputs() == cpu.inputs() && l.outputs() == cpu.outputs() },
        Error,
    > with {alloc, panic} {
        let (weights, biases) = (cpu.weights(), cpu.biases());
        let w = Matrix::from_host(gpu, weights)?;
        let (rows, cols) = (w.rows(), w.cols());
        // `weights()` says it, but a measure of a reference's a call gives
        // isn't known where it's called (FRICTION.md).
        if rows != cpu.inputs() || cols != cpu.outputs() {
            panic("a layer's weights of another shape than it");
        }
        let mut b = Matrix::zeros(gpu, 1, cols)?;
        b.copy_from(biases)?;
        let Some(n) = checked_mul(rows, cols) else {
            panic("a layer with more weights than a `usize` counts");
        };
        let Some(count) = checked_add(n, cols) else {
            panic("a layer with more weights than a `usize` counts");
        };
        Ok(Linear {
            gpu,
            dw: Matrix::zeros(gpu, rows, cols)?,
            db: Matrix::zeros(gpu, 1, cols)?,
            x: Matrix::zeros(gpu, 0, rows)?,
            count,
            w,
            b,
        })
    }
}

impl<'g> Layer for Linear<'g> {
    type Batch = Matrix<'g>;

    #[measure]
    fn inputs(&self) -> usize { self.w.rows() }

    #[measure]
    fn outputs(&self) -> usize { self.w.cols() }

    /// Its weights row by row, then its biases.
    #[measure]
    fn parameters(&self) -> usize { self.count }

    fn forward(
        &mut self,
        x: { x: Matrix<'g> | x.cols() == self.inputs() },
    ) -> Result<{ y: Matrix<'g> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let mut y = Matrix::zeros(self.gpu, x.rows(), self.w.cols())?;
        let (k, n) = (dim(self.w.rows()), dim(self.w.cols()));
        let len = y.len();
        self.gpu.linear.run(
            len,
            &[y.write(), x.read(), self.w.read(), self.b.read(), Arg::of(&k), Arg::of(&n)],
        )?;
        self.x = x;
        Ok(y)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<'g> | dy.cols() == self.outputs() },
    ) -> Result<
        { dx: Matrix<'g> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) },
        Error,
    > with {alloc, panic} {
        self.gradients(&dy)?;
        let mut dx = Matrix::zeros(self.gpu, dy.rows(), self.w.rows())?;
        let (k, n) = (dim(self.w.cols()), dim(self.w.rows()));
        let len = dx.len();
        self.gpu.mul_nt.run(
            len,
            &[dx.write(), dy.read(), self.w.read(), Arg::of(&k), Arg::of(&n)],
        )?;
        Ok(dx)
    }

    fn learn(&mut self, dy: { dy: Matrix<'g> | dy.cols() == self.outputs() }) -> Result<(), Error>
    with {alloc, panic}
    { self.gradients(&dy) }

    fn step(&mut self, rate: f32) -> Result<(), Error> with alloc {
        descend(self.gpu, &mut self.w, &mut self.dw, rate)?;
        descend(self.gpu, &mut self.b, &mut self.db, rate)
    }

    fn save(&self, to: &mut List<f32>) -> Result<(), Error> with {alloc, panic} {
        to.extend_from_slice(self.w.to_host()?.as_slice());
        to.extend_from_slice(self.b.to_host()?.as_slice());
        Ok(())
    }

    fn load(&mut self, from: { w: &[f32] | w.len() == self.parameters() }) -> Result<(), Error>
    with panic
    {
        let n = self.w.len();
        self.w.copy_from(from.slice(0..n))?;
        self.b.copy_from(from.slice(n..from.len()))
    }
}

impl<'g> Linear<'g> {
    /// Adds the gradients of a batch whose output's gradient is `dy` to
    /// the weights' and biases', as `nn`'s `Linear` does: `dw += xᵀ dy` and
    /// `db += dy`'s rows, each in order of the rows. Panics unless `dy` has
    /// as many rows as the last batch `forward` was given.
    fn gradients(
        &mut self,
        dy: { dy: &Matrix<'g> | dy.cols() == self.outputs() },
    ) -> Result<(), Error>
    with {alloc, panic}
    ensures
        self.inputs() == old(self.inputs())
            && self.outputs() == old(self.outputs())
            && self.parameters() == old(self.parameters()),
    {
        if dy.rows() != self.x.rows() {
            panic("`backward` given a batch of another size than `forward` was");
        }
        let (rows, m, n) = (dim(dy.rows()), dim(self.w.rows()), dim(self.w.cols()));
        let len = self.dw.len();
        self.gpu.mul_tn_add.run(
            len,
            &[self.dw.write(), self.x.read(), dy.read(), Arg::of(&rows), Arg::of(&m), Arg::of(&n)],
        )?;
        accumulate(self.gpu, &mut self.db, dy)
    }
}

/// `y = max(x, 0)`, element by element, as `nn::dense::Relu`: `x` where
/// it's more than 0, and 0 elsewhere, a NaN included.
#[derive(Discard)]
export struct Relu<'g> {
    gpu: &'g Gpu<'g>,
    width: usize,
    /// 1 where the last batch `forward` was given was more than 0, and 0
    /// elsewhere.
    on: Buffer<'g, u8>,
}

impl<'g> Relu<'g> {
    /// A layer of rows `width` wide.
    export fn new(
        gpu: &'g Gpu<'g>,
        width: usize,
    ) -> Result<{ r: Relu<'g> | r.inputs() == width && r.outputs() == width }, Error> {
        let on = Buffer::zeros(gpu.ctx, 0)?;
        Ok(Relu { gpu, width, on })
    }
}

impl<'g> Layer for Relu<'g> {
    type Batch = Matrix<'g>;

    #[measure]
    fn inputs(&self) -> usize { self.width }

    #[measure]
    fn outputs(&self) -> usize { self.width }

    #[measure]
    fn parameters(&self) -> usize { 0 }

    fn forward(
        &mut self,
        x: { x: Matrix<'g> | x.cols() == self.inputs() },
    ) -> Result<{ y: Matrix<'g> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let mut y = x;
        let n = y.len();
        if self.on.len() != n {
            self.on = Buffer::zeros(self.gpu.ctx, n)?;
        }
        self.gpu.relu.run(n, &[y.write(), self.on.write()])?;
        Ok(y)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<'g> | dy.cols() == self.outputs() },
    ) -> Result<
        { dx: Matrix<'g> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) },
        Error,
    > with {alloc, panic} {
        let mut dx = dy;
        let n = dx.len();
        if n != self.on.len() {
            panic("`backward` given a batch of another size than `forward` was");
        }
        self.gpu.relu_back.run(n, &[dx.write(), self.on.read()])?;
        Ok(dx)
    }

    fn learn(&mut self, _dy: { dy: Matrix<'g> | dy.cols() == self.outputs() }) -> Result<(), Error>
    with {alloc, panic}
    { Ok(()) }

    fn step(&mut self, _rate: f32) -> Result<(), Error> with alloc { Ok(()) }

    fn save(&self, _to: &mut List<f32>) -> Result<(), Error> with {alloc, panic} { Ok(()) }

    fn load(&mut self, _from: { w: &[f32] | w.len() == self.parameters() }) -> Result<(), Error>
    with panic
    { Ok(()) }
}

/// Element `i` of `x w + b`, `x` a row of `k` a row and `w` `k` by `n`:
/// `x[r][kk] * w[kk][j]` added to 0, `kk` from 0 up, then `b[j]`, as `nn`'s
/// `mul` and `add_row` add.
#[kernel]
fn linear(i: usize, y: &mut f32, x: &[f32], w: &[f32], b: &[f32], k: u32, n: u32) with {} {
    let Some((r, j)) = split(i, n) else {
        return;
    };
    let mut xi = r as u64 * k as u64;
    let mut wi = j as u64;
    let mut s = 0.0f32;
    for _ in 0..k {
        if xi >= x.len() as u64 || wi >= w.len() as u64 {
            return;
        }
        s = s + x[xi as usize] * w[wi as usize];
        xi = xi + 1;
        let Some(next) = checked_add(wi, n as u64) else {
            return;
        };
        wi = next;
    }
    if j as usize < b.len() {
        *y = s + b[j as usize];
    }
}

/// Element `i` of `c + aᵀ b`, `a` `rows` by `m` and `b` `rows` by `n`:
/// `a[k][r] * b[k][j]` added to `c`, `k` from 0 up, as `matrix::mul_tn_add`.
#[kernel]
fn mul_tn_add(i: usize, c: &mut f32, a: &[f32], b: &[f32], rows: u32, m: u32, n: u32) with {} {
    let Some((r, j)) = split(i, n) else {
        return;
    };
    let (mut ai, mut bi) = (r as u64, j as u64);
    let mut s = *c;
    for _ in 0..rows {
        if ai >= a.len() as u64 || bi >= b.len() as u64 {
            return;
        }
        s = s + a[ai as usize] * b[bi as usize];
        let (Some(na), Some(nb)) = (checked_add(ai, m as u64), checked_add(bi, n as u64)) else {
            return;
        };
        ai = na;
        bi = nb;
    }
    *c = s;
}

/// Element `i` of `a bᵀ`, `a` a row of `k` a row and `b` `n` by `k`:
/// `a[r][kk] * b[j][kk]` added to 0, `kk` from 0 up, as `matrix::mul_nt`.
#[kernel]
fn mul_nt(i: usize, c: &mut f32, a: &[f32], b: &[f32], k: u32, n: u32) with {} {
    let Some((r, j)) = split(i, n) else {
        return;
    };
    let (mut ai, mut bi) = (r as u64 * k as u64, j as u64 * k as u64);
    let mut s = 0.0f32;
    for _ in 0..k {
        if ai >= a.len() as u64 || bi >= b.len() as u64 {
            return;
        }
        s = s + a[ai as usize] * b[bi as usize];
        ai = ai + 1;
        bi = bi + 1;
    }
    *c = s;
}

/// `x` if it's more than 0, and 0 elsewhere; `on`, whether it is.
#[kernel]
fn relu(_: usize, x: &mut f32, on: &mut u8) with {} {
    if *x > 0.0 {
        *on = 1;
    } else {
        *on = 0;
        *x = 0.0;
    }
}

/// `dy` where the input was more than 0, and 0 elsewhere.
#[kernel]
fn relu_back(_: usize, dy: &mut f32, on: &u8) with {} {
    if *on == 0 {
        *dy = 0.0;
    }
}
