//! Layers over images on a GPU: `Conv2d`, `MaxPool2d` and `MeanPool`, as
//! `nn::conv`'s, which lay images out as PyTorch does: channel `ch`'s
//! value at row `y`, column `x` is at `(ch * h + y) * w + x` of its row.

use alloc::list::List;
use core::num::{checked_add, checked_mul};
use cuda::{Arg, Buffer, Error};
use nn::Layer as _;
use rand::Rng;

use crate::{Gpu, Layer, Matrix, Shaped, accumulate, at, descend, dim, get, split};

/// A convolution, as `nn::conv::Conv2d`: each output channel is a
/// weighted sum of the `k` by `k` pixels around each pixel, of every input
/// channel, plus that channel's bias, worked out from each image's
/// patches, a row for each weight of an output channel.
#[derive(Discard)]
export struct Conv2d<'g> {
    gpu: &'g Gpu<'g>,
    /// What its kernels are told of its shape: `c`, `h`, `w`, `k`, `pad`,
    /// the output's `oh` and `ow`, `out`, then `k * k`, `c * k * k`, `oh *
    /// ow`, an image's patches' size, an output's, an input's, `h * w`, and
    /// `out * c * k * k`.
    d: [u32; 16],
    in_pixels: usize,
    inputs: usize,
    out_h: usize,
    out_w: usize,
    out_pixels: usize,
    outputs: usize,
    weights: Matrix<'g>,
    b: { b: Matrix<'g> | b.rows() == 1 && b.cols() == weights.rows() },
    dw: { d: Matrix<'g> | d.rows() == weights.rows() && d.cols() == weights.cols() },
    db: { d: Matrix<'g> | d.rows() == 1 && d.cols() == weights.rows() },
    /// The patches of the last batch `forward` was given, an image's
    /// after another's.
    patches: Matrix<'g>,
    /// How many images that batch had.
    batch: usize,
    /// How many weights it has, biases among them.
    count: { n: usize | n == weights.rows() * weights.cols() + weights.rows() },
}

impl<'g> Conv2d<'g> {
    /// A convolution of images of `c` channels `h` by `w` to `out` channels,
    /// by a kernel `k` by `k`, with `pad` zeros past each edge, its weights
    /// drawn as `nn::conv::Conv2d::new` draws them, the same from the same
    /// `rng`. Panics unless the kernel fits in the padded image.
    export fn new(
        gpu: &'g Gpu<'g>,
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        rng: &mut Rng,
    ) -> Result<
        { l: Conv2d<'g> | l.in_pixels() == h * w
            && l.inputs() == c * l.in_pixels()
            && l.out_h() == h + 2 * pad + 1 - k
            && l.out_w() == w + 2 * pad + 1 - k
            && l.out_pixels() == l.out_h() * l.out_w()
            && l.outputs() == out * l.out_pixels() },
        Error,
    > with {alloc, panic} {
        let cpu: nn::conv::Conv2d<f32> = nn::conv::Conv2d::new(h, w, c, out, k, pad, rng);
        Conv2d::of(gpu, h, w, c, out, k, pad, &cpu)
    }

    /// As `new`, with `nn::conv::Conv2d::he`'s weights.
    export fn he(
        gpu: &'g Gpu<'g>,
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        rng: &mut Rng,
    ) -> Result<
        { l: Conv2d<'g> | l.in_pixels() == h * w
            && l.inputs() == c * l.in_pixels()
            && l.out_h() == h + 2 * pad + 1 - k
            && l.out_w() == w + 2 * pad + 1 - k
            && l.out_pixels() == l.out_h() * l.out_w()
            && l.outputs() == out * l.out_pixels() },
        Error,
    > with {alloc, panic} {
        let cpu: nn::conv::Conv2d<f32> = nn::conv::Conv2d::he(h, w, c, out, k, pad, rng);
        Conv2d::of(gpu, h, w, c, out, k, pad, &cpu)
    }

    /// A copy of `cpu`, made with these sizes.
    fn of(
        gpu: &'g Gpu<'g>,
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        cpu: { l: &nn::conv::Conv2d<f32> | l.in_pixels() == h * w
            && l.inputs() == c * l.in_pixels()
            && l.out_h() == h + 2 * pad + 1 - k
            && l.out_w() == w + 2 * pad + 1 - k
            && l.out_pixels() == l.out_h() * l.out_w()
            && l.outputs() == out * l.out_pixels() },
    ) -> Result<
        { l: Conv2d<'g> | l.in_pixels() == h * w
            && l.inputs() == c * l.in_pixels()
            && l.out_h() == h + 2 * pad + 1 - k
            && l.out_w() == w + 2 * pad + 1 - k
            && l.out_pixels() == l.out_h() * l.out_w()
            && l.outputs() == out * l.out_pixels() },
        Error,
    > with panic {
        let weights = Matrix::from_host(gpu, cpu.weights())?;
        let (rows, cols) = (weights.rows(), weights.cols());
        let biases = cpu.biases();
        if biases.len() != rows {
            panic("a convolution with as many biases as outputs");
        }
        let mut b = Matrix::zeros(gpu, 1, rows)?;
        b.copy_from(biases)?;
        let (Some(n), Some(kk), Some(ock)) = (
            checked_mul(rows, cols),
            checked_mul(k, k),
            checked_mul(out, cols),
        ) else {
            panic("a layer with more weights than a `usize` counts");
        };
        let Some(count) = checked_add(n, rows) else {
            panic("a layer with more weights than a `usize` counts");
        };
        let Some(per) = checked_mul(cols, cpu.out_pixels()) else {
            panic("an image with more patches than a `usize` counts");
        };
        let d = [
            dim(c),
            dim(h),
            dim(w),
            dim(k),
            dim(pad),
            dim(cpu.out_h()),
            dim(cpu.out_w()),
            dim(out),
            dim(kk),
            dim(cols),
            dim(cpu.out_pixels()),
            dim(per),
            dim(cpu.outputs()),
            dim(cpu.inputs()),
            dim(cpu.in_pixels()),
            dim(ock),
        ];
        Ok(Conv2d {
            gpu,
            d,
            in_pixels: cpu.in_pixels(),
            inputs: cpu.inputs(),
            out_h: cpu.out_h(),
            out_w: cpu.out_w(),
            out_pixels: cpu.out_pixels(),
            outputs: cpu.outputs(),
            dw: Matrix::zeros(gpu, rows, cols)?,
            db: Matrix::zeros(gpu, 1, rows)?,
            patches: Matrix::zeros(gpu, 0, cpu.out_pixels())?,
            batch: 0,
            count,
            weights,
            b,
        })
    }

    /// How many pixels a channel of an image it takes has, `h * w`.
    #[measure]
    export fn in_pixels(&self) -> usize { self.in_pixels }

    /// How many pixels a channel of an image it makes has.
    #[measure]
    export fn out_pixels(&self) -> usize { self.out_pixels }

    /// How many rows of pixels an image it makes has.
    #[measure]
    export fn out_h(&self) -> usize { self.out_h }

    /// How many pixels a row of an image it makes has.
    #[measure]
    export fn out_w(&self) -> usize { self.out_w }

    /// Adds the gradients of a batch whose output's gradient is `dy` to
    /// the weights' and biases', as `nn`'s `Conv2d` does: each image's, a
    /// thread an element, then the images', in order. Panics unless `dy` has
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
        if dy.rows() != self.batch {
            panic("`backward` given a batch of another size than `forward` was");
        }
        let gpu = self.gpu;
        let mut t = Matrix::zeros(gpu, dy.rows(), self.dw.len())?;
        let n = t.len();
        gpu.dots.run(n, &[t.write(), dy.read(), self.patches.read(), Arg::of(&self.d)])?;
        accumulate(gpu, &mut self.dw, &t)?;
        let mut s = Matrix::zeros(gpu, dy.rows(), self.db.len())?;
        let n = s.len();
        gpu.sums.run(n, &[s.write(), dy.read(), Arg::of(&self.d)])?;
        accumulate(gpu, &mut self.db, &s)
    }
}

impl<'g> Layer for Conv2d<'g> {
    type Batch = Matrix<'g>;

    #[measure]
    fn inputs(&self) -> usize { self.inputs }

    #[measure]
    fn outputs(&self) -> usize { self.outputs }

    /// Its weights row by row, then its biases.
    #[measure]
    fn parameters(&self) -> usize { self.count }

    fn forward(
        &mut self,
        x: { x: Matrix<'g> | x.cols() == self.inputs() },
    ) -> Result<{ y: Matrix<'g> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let gpu = self.gpu;
        let Some(prows) = checked_mul(x.rows(), self.weights.cols()) else {
            panic("a batch with more patches than a `usize` counts");
        };
        let mut p = Matrix::zeros(gpu, prows, self.out_pixels)?;
        let n = p.len();
        gpu.patches.run(n, &[p.write(), x.read(), Arg::of(&self.d)])?;
        let mut y = Matrix::zeros(gpu, x.rows(), self.outputs)?;
        let n = y.len();
        gpu.conv.run(
            n,
            &[y.write(), p.read(), self.weights.read(), self.b.read(), Arg::of(&self.d)],
        )?;
        self.patches = p;
        self.batch = x.rows();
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
        let mut dx = Matrix::zeros(self.gpu, dy.rows(), self.inputs)?;
        let n = dx.len();
        self.gpu.conv_back.run(n, &[dx.write(), dy.read(), self.weights.read(), Arg::of(&self.d)])?;
        Ok(dx)
    }

    fn learn(&mut self, dy: { dy: Matrix<'g> | dy.cols() == self.outputs() }) -> Result<(), Error>
    with {alloc, panic}
    { self.gradients(&dy) }

    fn step(&mut self, rate: f32) -> Result<(), Error> with alloc {
        descend(self.gpu, &mut self.weights, &mut self.dw, rate)?;
        descend(self.gpu, &mut self.b, &mut self.db, rate)
    }

    fn save(&self, to: &mut List<f32>) -> Result<(), Error> with {alloc, panic} {
        to.extend_from_slice(self.weights.to_host()?.as_slice());
        to.extend_from_slice(self.b.to_host()?.as_slice());
        Ok(())
    }

    fn load(&mut self, from: { w: &[f32] | w.len() == self.parameters() }) -> Result<(), Error>
    with panic
    {
        let n = self.weights.len();
        self.weights.copy_from(from.slice(0..n))?;
        self.b.copy_from(from.slice(n..from.len()))
    }
}

/// The greatest of each 2 by 2 pixels, channel by channel, as
/// `nn::conv::MaxPool2d`: of several greatest, the first in the order (0,
/// 0), (0, 1), (1, 0), (1, 1) is the one whose gradient is `dy`.
#[derive(Discard)]
export struct MaxPool2d<'g> {
    gpu: &'g Gpu<'g>,
    /// `h`, `w`, `oh`, `ow`, `h * w`, `oh * ow`, an output's size and an
    /// input's.
    d: [u32; 8],
    in_pixels: usize,
    inputs: usize,
    out_pixels: usize,
    outputs: usize,
    /// Where in its image each output of the last batch came from.
    from: Buffer<'g, u32>,
    batch: usize,
}

impl<'g> MaxPool2d<'g> {
    /// Pooling of images of `c` channels `h` by `w`.
    export fn new(
        gpu: &'g Gpu<'g>,
        h: usize,
        w: usize,
        c: usize,
    ) -> Result<
        { p: MaxPool2d<'g> | p.in_pixels() == h * w
            && p.inputs() == c * p.in_pixels()
            && p.out_pixels() == h / 2 * (w / 2)
            && p.outputs() == c * p.out_pixels() },
        Error,
    > with panic {
        let cpu: nn::conv::MaxPool2d<f32> = nn::conv::MaxPool2d::new(h, w, c);
        let d = [
            dim(h),
            dim(w),
            dim(h / 2),
            dim(w / 2),
            dim(cpu.in_pixels()),
            dim(cpu.out_pixels()),
            dim(cpu.outputs()),
            dim(cpu.inputs()),
        ];
        Ok(MaxPool2d {
            gpu,
            d,
            in_pixels: cpu.in_pixels(),
            inputs: cpu.inputs(),
            out_pixels: cpu.out_pixels(),
            outputs: cpu.outputs(),
            from: Buffer::zeros(gpu.ctx, 0)?,
            batch: 0,
        })
    }

    /// How many pixels a channel of an image it takes has, `h * w`.
    #[measure]
    export fn in_pixels(&self) -> usize { self.in_pixels }

    /// How many pixels a channel of an image it makes has, `(h / 2) * (w /
    /// 2)`.
    #[measure]
    export fn out_pixels(&self) -> usize { self.out_pixels }
}

impl<'g> Layer for MaxPool2d<'g> {
    type Batch = Matrix<'g>;

    #[measure]
    fn inputs(&self) -> usize { self.inputs }

    #[measure]
    fn outputs(&self) -> usize { self.outputs }

    #[measure]
    fn parameters(&self) -> usize { 0 }

    fn forward(
        &mut self,
        x: { x: Matrix<'g> | x.cols() == self.inputs() },
    ) -> Result<{ y: Matrix<'g> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let mut y = Matrix::zeros(self.gpu, x.rows(), self.outputs)?;
        let n = y.len();
        if self.from.len() != n {
            self.from = Buffer::zeros(self.gpu.ctx, n)?;
        }
        self.gpu.pool.run(n, &[y.write(), self.from.write(), x.read(), Arg::of(&self.d)])?;
        self.batch = x.rows();
        Ok(y)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<'g> | dy.cols() == self.outputs() },
    ) -> Result<
        { dx: Matrix<'g> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) },
        Error,
    > with {alloc, panic} {
        if dy.rows() != self.batch {
            panic("`backward` given a batch of another size than `forward` was");
        }
        let mut dx = Matrix::zeros(self.gpu, dy.rows(), self.inputs)?;
        let n = dx.len();
        self.gpu.pool_back.run(n, &[dx.write(), dy.read(), self.from.read(), Arg::of(&self.d)])?;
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

/// Each channel's mean over the image, as `nn::conv::MeanPool`: the sum of
/// its pixels, in order from 0, over `h * w`.
#[derive(Discard)]
export struct MeanPool<'g> { gpu: &'g Gpu<'g>, pixels: usize, inputs: usize, outputs: usize }

impl<'g> MeanPool<'g> {
    /// The mean of each channel of images of `c` channels `h` by `w`.
    export fn new(
        gpu: &'g Gpu<'g>,
        h: usize,
        w: usize,
        c: usize,
    ) -> { p: MeanPool<'g> | p.pixels() == h * w && p.inputs() == c * p.pixels() && p.outputs() == c }
    with panic
    {
        let cpu: nn::conv::MeanPool<f32> = nn::conv::MeanPool::new(h, w, c);
        MeanPool { gpu, pixels: cpu.pixels(), inputs: cpu.inputs(), outputs: cpu.outputs() }
    }

    /// How many pixels a channel of an image it takes has, `h * w`.
    #[measure]
    export fn pixels(&self) -> usize { self.pixels }
}

impl<'g> Layer for MeanPool<'g> {
    type Batch = Matrix<'g>;

    #[measure]
    fn inputs(&self) -> usize { self.inputs }

    #[measure]
    fn outputs(&self) -> usize { self.outputs }

    #[measure]
    fn parameters(&self) -> usize { 0 }

    fn forward(
        &mut self,
        x: { x: Matrix<'g> | x.cols() == self.inputs() },
    ) -> Result<{ y: Matrix<'g> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }, Error>
    with {alloc, panic}
    {
        let mut y = Matrix::zeros(self.gpu, x.rows(), self.outputs)?;
        let (pixels, count) = (dim(self.pixels), f32::nearest(self.pixels));
        let n = y.len();
        self.gpu.mean.run(n, &[y.write(), x.read(), Arg::of(&pixels), Arg::of(&count)])?;
        Ok(y)
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<'g> | dy.cols() == self.outputs() },
    ) -> Result<
        { dx: Matrix<'g> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) },
        Error,
    > with {alloc, panic} {
        let mut dx = Matrix::zeros(self.gpu, dy.rows(), self.inputs)?;
        let (pixels, count) = (dim(self.pixels), f32::nearest(self.pixels));
        let n = dx.len();
        self.gpu.mean_back.run(n, &[dx.write(), dy.read(), Arg::of(&pixels), Arg::of(&count)])?;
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

/// `g[base..base + len]`, or `None` past `g`'s end.
fn part(g: &[f32], base: u64, len: u32) -> Option<&[f32]> with {} {
    if base > g.len() as u64 || g.len() as u64 - base < len as u64 {
        return None;
    }
    Some(g.slice(base as usize..base as usize + len as usize))
}

/// `x[plane + p]`, or `None` past its end.
fn pick(x: &[f32], plane: u64, p: u64) -> Option<f32> with {} { get(x, checked_add(plane, p)?) }

/// Element `i` of a batch's patches: image `n`'s value for weight `q`,
/// `(ch, ky, kx)`, at output pixel `(oy, ox)`, the input's pixel `(oy + ky
/// - pad, ox + kx - pad)` of channel `ch`, or 0 past its edge.
#[kernel]
fn patches(i: usize, p: &mut f32, x: &[f32], d: [u32; 16]) with {} {
    let [c, h, w, k, pad, _, ow, _, kk, _, opix, per, _, _, _, _] = d;
    let Some((n, rest)) = split(i, per) else {
        return;
    };
    let Some((q, pix)) = split(rest as usize, opix) else {
        return;
    };
    let (Some((ch, kq)), Some((oy, ox))) = (split(q as usize, kk), split(pix as usize, ow)) else {
        return;
    };
    let Some((ky, kx)) = split(kq as usize, k) else {
        return;
    };
    let (y, x0) = (oy as u64 + ky as u64, ox as u64 + kx as u64);
    let (pad, h, w) = (pad as u64, h as u64, w as u64);
    if y < pad || y - pad >= h || x0 < pad || x0 - pad >= w {
        *p = 0.0;
        return;
    }
    let Some(r) = at(n as u64, c as u64, ch as u64) else {
        return;
    };
    let Some(r) = at(r, h, y - pad) else {
        return;
    };
    let Some(r) = at(r, w, x0 - pad) else {
        return;
    };
    if let Some(v) = get(x, r) {
        *p = v;
    }
}

/// Element `i` of a batch's output: image `n`'s channel `o` at pixel
/// `pix`, `w[o][q] * p[n][q][pix]` added to 0, `q` from 0 up, then the
/// bias, as `nn`'s `mul` and its bias add it.
#[kernel]
fn conv(i: usize, y: &mut f32, p: &[f32], wt: &[f32], b: &[f32], d: [u32; 16]) with {} {
    let [_, _, _, _, _, _, _, _, _, ckk, opix, _, osize, _, _, _] = d;
    let Some((n, rest)) = split(i, osize) else {
        return;
    };
    let Some((o, pix)) = split(rest as usize, opix) else {
        return;
    };
    let Some(wbase) = at(o as u64, ckk as u64, 0) else {
        return;
    };
    let Some(pbase) = at(n as u64, ckk as u64, 0) else {
        return;
    };
    let Some(pbase) = at(pbase, opix as u64, pix as u64) else {
        return;
    };
    let (mut wi, mut pi) = (wbase, pbase);
    let mut s = 0.0f32;
    for _ in 0..ckk {
        if wi >= wt.len() as u64 || pi >= p.len() as u64 {
            return;
        }
        s = s + wt[wi as usize] * p[pi as usize];
        wi = wi + 1;
        let Some(next) = checked_add(pi, opix as u64) else {
            return;
        };
        pi = next;
    }
    if o as usize < b.len() {
        *y = s + b[o as usize];
    }
}

/// Element `i` of a batch's images' weight gradients: image `n`'s `g[o] ·
/// p[q]`, `g[o][j] * p[q][j]` added to 0, `j` from 0 up, as `nn`'s
/// `mul_nt` adds.
#[kernel]
fn dots(i: usize, t: &mut f32, g: &[f32], p: &[f32], d: [u32; 16]) with {} {
    let [_, _, _, _, _, _, _, out, _, ckk, opix, _, _, _, _, ock] = d;
    let Some((n, rest)) = split(i, ock) else {
        return;
    };
    let Some((o, q)) = split(rest as usize, ckk) else {
        return;
    };
    let (Some(gr), Some(pr)) = (
        at(n as u64, out as u64, o as u64),
        at(n as u64, ckk as u64, q as u64),
    ) else {
        return;
    };
    let (Some(ga), Some(pa)) = (at(gr, opix as u64, 0), at(pr, opix as u64, 0)) else {
        return;
    };
    let (Some(gs), Some(ps)) = (part(g, ga, opix), part(p, pa, opix)) else {
        return;
    };
    if gs.len() == ps.len() {
        let mut s = 0.0f32;
        for j in 0..gs.len() {
            s = s + gs[j] * ps[j];
        }
        *t = s;
    }
}

/// Element `i` of a batch's images' bias gradients: image `n`'s sum of
/// `g[o]`, in order from 0.
#[kernel]
fn sums(i: usize, t: &mut f32, g: &[f32], d: [u32; 16]) with {} {
    let [_, _, _, _, _, _, _, _, _, _, opix, _, _, _, _, _] = d;
    let Some(ga) = at(i as u64, opix as u64, 0) else {
        return;
    };
    if let Some(gs) = part(g, ga, opix) {
        let mut s = 0.0f32;
        for j in 0..gs.len() {
            s = s + gs[j];
        }
        *t = s;
    }
}

/// Element `i` of the gradient of a batch's input: of image `n`, channel
/// `ch`, pixel `(y, x)`, for each `(ky, kx)` in order that puts an output
/// pixel there, `(oy, ox) = (y + pad - ky, x + pad - kx)`, that patch
/// value's gradient, `w[o][q] * g[o][oy][ox]` added to 0, `o` from 0 up;
/// those added to 0 in turn, as `nn` adds each patch's back.
#[kernel]
fn conv_back(i: usize, dx: &mut f32, g: &[f32], wt: &[f32], d: [u32; 16]) with {} {
    let [_, _, w, k, pad, oh, ow, out, _, ckk, opix, _, _, isize, img, _] = d;
    let Some((n, rest)) = split(i, isize) else {
        return;
    };
    let Some((ch, pix)) = split(rest as usize, img) else {
        return;
    };
    let Some((y, x)) = split(pix as usize, w) else {
        return;
    };
    let (yp, xp) = (y as u64 + pad as u64, x as u64 + pad as u64);
    let Some(gn) = at(n as u64, out as u64, 0) else {
        return;
    };
    let mut s = 0.0f32;
    for ky in 0..k {
        if yp < ky as u64 || yp - ky as u64 >= oh as u64 {
            continue;
        }
        let oy = yp - ky as u64;
        for kx in 0..k {
            if xp < kx as u64 || xp - kx as u64 >= ow as u64 {
                continue;
            }
            let ox = xp - kx as u64;
            let Some(q) = at(ch as u64, k as u64, ky as u64) else {
                return;
            };
            let Some(q) = at(q, k as u64, kx as u64) else {
                return;
            };
            let Some(op) = at(oy, ow as u64, ox) else {
                return;
            };
            let Some(gi) = at(gn, opix as u64, op) else {
                return;
            };
            let mut wi = q;
            let mut gi = gi;
            let mut dp = 0.0f32;
            for _ in 0..out {
                if wi >= wt.len() as u64 || gi >= g.len() as u64 {
                    return;
                }
                dp = dp + wt[wi as usize] * g[gi as usize];
                let (Some(nw), Some(ng)) = (
                    checked_add(wi, ckk as u64),
                    checked_add(gi, opix as u64),
                ) else {
                    return;
                };
                wi = nw;
                gi = ng;
            }
            s = s + dp;
        }
    }
    *dx = s;
}

/// Element `i` of a batch's pooled images: of image `n`, channel `ch`, the
/// greatest of the 2 by 2 pixels at `(2 oy, 2 ox)`, the first of several;
/// and `from`, where it is in its image.
#[kernel]
fn pool(i: usize, y: &mut f32, from: &mut u32, x: &[f32], d: [u32; 8]) with {} {
    let [_, w, _, ow, img, opix, osize, isize] = d;
    let Some((n, rest)) = split(i, osize) else {
        return;
    };
    let Some((ch, pix)) = split(rest as usize, opix) else {
        return;
    };
    let Some((oy, ox)) = split(pix as usize, ow) else {
        return;
    };
    let Some(plane) = at(n as u64, isize as u64, 0) else {
        return;
    };
    let Some(plane) = at(ch as u64, img as u64, plane) else {
        return;
    };
    let Some(p00) = at(2 * oy as u64, w as u64, 2 * ox as u64) else {
        return;
    };
    let (Some(p01), Some(p10)) = (checked_add(p00, 1), checked_add(p00, w as u64)) else {
        return;
    };
    let Some(p11) = checked_add(p10, 1) else {
        return;
    };
    let Some(mut best) = pick(x, plane, p00) else {
        return;
    };
    let mut at_best = p00;
    let (Some(v01), Some(v10), Some(v11)) = (
        pick(x, plane, p01),
        pick(x, plane, p10),
        pick(x, plane, p11),
    ) else {
        return;
    };
    if v01 > best {
        best = v01;
        at_best = p01;
    }
    if v10 > best {
        best = v10;
        at_best = p10;
    }
    if v11 > best {
        best = v11;
        at_best = p11;
    }
    let Some(f) = at(ch as u64, img as u64, at_best) else {
        return;
    };
    if f > 4294967295 {
        return;
    }
    *y = best;
    *from = f as u32;
}

/// Element `i` of the gradient of a batch's input: `dy` of the output its
/// pixel is in, if it's that output's greatest, and 0 elsewhere.
#[kernel]
fn pool_back(i: usize, dx: &mut f32, g: &[f32], from: &[u32], d: [u32; 8]) with {} {
    let [_, w, oh, ow, img, opix, osize, isize] = d;
    let Some((n, j)) = split(i, isize) else {
        return;
    };
    let Some((ch, pix)) = split(j as usize, img) else {
        return;
    };
    let Some((y, x)) = split(pix as usize, w) else {
        return;
    };
    let (oy, ox) = (y / 2, x / 2);
    if oy >= oh || ox >= ow {
        return;
    }
    let Some(o) = at(ch as u64, opix as u64, oy as u64 * ow as u64 + ox as u64) else {
        return;
    };
    let Some(o) = at(n as u64, osize as u64, o) else {
        return;
    };
    if o >= from.len() as u64 || from[o as usize] != j {
        return;
    }
    if let Some(v) = get(g, o) {
        *dx = v;
    }
}

/// Element `i` of a batch's means: the sum of row `i` of `x`'s `pixels`,
/// in order from 0, over `count`.
#[kernel]
fn mean(i: usize, y: &mut f32, x: &[f32], pixels: u32, count: f32) with {} {
    let Some(base) = at(i as u64, pixels as u64, 0) else {
        return;
    };
    let Some(row) = part(x, base, pixels) else {
        return;
    };
    let mut s = 0.0f32;
    for p in 0..row.len() {
        s = s + row[p];
    }
    *y = s / count;
}

/// Element `i` of the gradient of a batch's input: `dy` of its channel
/// over `count`.
#[kernel]
fn mean_back(i: usize, dx: &mut f32, g: &[f32], pixels: u32, count: f32) with {} {
    let Some((k, _)) = split(i, pixels) else {
        return;
    };
    if let Some(v) = get(g, k as u64) {
        *dx = v / count;
    }
}
