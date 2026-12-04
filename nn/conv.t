//! Layers over images: `Conv2d`, a convolution, `MaxPool2d`, the greatest
//! of each 2 by 2, and `MeanPool`, each channel's mean over the image.
//!
//! An image is a row of a batch: `c` channels, each a plane of `h` by `w`
//! pixels, row by row, as PyTorch lays them out: the value of channel `ch`
//! at row `y`, column `x` is at `(ch * h + y) * w + x`. Each layer makes
//! images laid out the same, so a `Linear` after them takes them as
//! PyTorch's would. A `Shape` says how big an image is, and its invariants
//! are what prove such an index is in range, a product of two numbers at a
//! time.

use alloc::list::List;
use core::num::{Float, checked_add, checked_mul};
use core::ops::Range;
use matrix::{Matrix, add, mul, mul_nt};
use rand::Rng;

use crate::{Layer, bound, uniform, zero};

/// How big an image is: `c` channels of `h` by `w` pixels.
#[derive(Copy, Discard)]
export struct Shape {
    h: usize,
    w: usize,
    c: usize,
    pixels: { p: usize | p == h * w },
    size: { s: usize | s == c * pixels },
}

impl Shape {
    /// An image of `c` channels `h` by `w`, or `None` if that's more values
    /// than a `usize` counts.
    export fn new(
        h: usize,
        w: usize,
        c: usize,
    ) -> Option<{ s: Shape | s.h() == h && s.w() == w && s.c() == c }> {
        let Some(pixels) = checked_mul(h, w) else {
            return None;
        };
        let Some(size) = checked_mul(c, pixels) else {
            return None;
        };
        Some(Shape { h, w, c, pixels, size })
    }

    /// How many rows of pixels.
    #[measure]
    export fn h(&self) -> usize { self.h }

    /// How many pixels a row.
    #[measure]
    export fn w(&self) -> usize { self.w }

    /// How many channels.
    #[measure]
    export fn c(&self) -> usize { self.c }

    /// How many pixels a channel has, `h() * w()`.
    #[measure]
    export fn pixels(&self) -> usize { self.pixels }

    /// How many values, `c() * pixels()`.
    #[measure]
    export fn size(&self) -> usize { self.size }

    /// The pixel in row `y`, column `x`, as an index of a channel's pixels.
    export fn at(
        &self,
        y: { y: usize | y < self.h() },
        x: { x: usize | x < self.w() },
    ) -> { p: usize | p < self.pixels() } { y * self.w + x }

    /// Where pixel `p` of channel `ch` is, in an image's values.
    export fn index(
        &self,
        ch: { ch: usize | ch < self.c() },
        p: { p: usize | p < self.pixels() },
    ) -> { i: usize | i < self.size() } { ch * self.pixels + p }

    /// Row `y` of a channel's pixels.
    export fn line<'a, F>(
        &self,
        plane: { s: &'a [F] | s.len() == self.pixels() },
        y: { y: usize | y < self.h() },
    ) -> { r: &'a [F] | r.len() == self.w() } {
        let start = y * self.w;
        plane.slice(start..start + self.w)
    }

    /// Row `y` of a channel's pixels, to change.
    export fn line_mut<'a, F>(
        &self,
        plane: { s: &'a mut [F] | s.len() == self.pixels() },
        y: { y: usize | y < self.h() },
    ) -> { r: &'a mut [F] | r.len() == self.w() } {
        let start = y * self.w;
        plane.slice_mut(start..start + self.w)
    }

    /// Channel `ch`'s pixels, of `img`.
    export fn plane<'a, F>(
        &self,
        img: { s: &'a [F] | s.len() == self.size() },
        ch: { ch: usize | ch < self.c() },
    ) -> { r: &'a [F] | r.len() == self.pixels() } {
        let start = ch * self.pixels;
        img.slice(start..start + self.pixels)
    }

    /// Channel `ch`'s pixels, of `img`, to change.
    export fn plane_mut<'a, F>(
        &self,
        img: { s: &'a mut [F] | s.len() == self.size() },
        ch: { ch: usize | ch < self.c() },
    ) -> { r: &'a mut [F] | r.len() == self.pixels() } {
        let start = ch * self.pixels;
        img.slice_mut(start..start + self.pixels)
    }
}

/// The shape of images of `c` channels `h` by `w`. Panics if that's more
/// values than a `usize` counts.
fn shape(h: usize, w: usize, c: usize) -> { s: Shape | s.h() == h && s.w() == w && s.c() == c }
with panic
{
    match Shape::new(h, w, c) {
        Some(s) => s,
        None => panic("an image with more values than a `usize` counts"),
    }
}

/// `n + 2 pad`, a side of an image padded. Panics if that's more than a
/// `usize` counts.
fn padded(n: usize, pad: usize) -> { v: usize | v == n + 2 * pad } with panic {
    match checked_add(pad, pad) {
        Some(p2) => match checked_add(n, p2) {
            Some(v) => v,
            None => panic("more values than a `usize` counts"),
        },
        None => panic("more values than a `usize` counts"),
    }
}

/// The columns `ox` of an output row, `ow` wide, whose pixel `kx` across in
/// the kernel is in the input, `w` wide past `pad` zeros: `pad <= ox + kx <
/// w + pad`. `None` if there are none.
fn inside(
    ow: usize,
    w: usize,
    pad: usize,
    kx: usize,
) -> Option<
    { r: Range<usize> | r.start() <= r.end()
        && r.end() <= ow
        && pad <= r.start() + kx
        && r.end() + kx <= w + pad },
> with panic {
    let lo = if kx < pad { pad - kx } else { 0 };
    let Some(wp) = checked_add(w, pad) else {
        panic("more values than a `usize` counts");
    };
    let hi = if wp <= kx { 0 } else if wp - kx < ow { wp - kx } else { ow };
    if hi <= lo { None } else { Some(lo..hi) }
}

/// Adds an image's gradients to a convolution's weights' and biases': to
/// `dw`, `g pᵀ`, `g` the gradient of its output, a row a channel, and `p`
/// its patches, a row a weight, each element added in order from 0, as
/// `mul` adds; and to each of `db`, the sum of its channel's, in order from
/// 0. The image's own, then added: so a GPU works out every image's at
/// once, and gives the same bits.
fn gradients_of<F: Float>(
    dw: &mut Matrix<F>,
    db: { d: &mut [F] | d.len() == dw.rows() },
    g: { g: &Matrix<F> | g.rows() == dw.rows() },
    p: { p: &Matrix<F> | p.rows() == dw.cols() && p.cols() == g.cols() },
) with {alloc, panic} ensures dw.rows() == old(dw.rows()) && dw.cols() == old(dw.cols()) {
    let t = mul_nt(g, p);
    add(dw.as_mut_slice(), t.as_slice());
    for o in 0..g.rows() {
        let row = g.row(o);
        let mut s = 0.0;
        for j in 0..row.len() {
            s = s + row[j];
        }
        db[o] = db[o] + s;
    }
}

/// A convolution: each output channel is a weighted sum of the `k` by `k`
/// pixels around each pixel, of every input channel, plus that channel's
/// bias. Pixels past the image's edge, `pad` of them each side, are 0. It
/// moves a pixel at a time, so the output is `h + 2 pad - k + 1` high and
/// as much wider than `w`.
///
/// It's worked out a product an image: the image's *patches* (im2col), a
/// matrix with a row for each weight of an output channel, in the order
/// (input channel, kernel row, kernel column), and a column for each
/// output pixel, the value that weight is multiplied by there; then the
/// weights, `out` by `c * k * k` (PyTorch's, flattened), times that. Each
/// output channel's pixels are a row of the product, as the output lays
/// them out, and its inner loop runs along them.
#[derive(Discard where F: Discard)]
export struct Conv2d<F> {
    input: Shape,
    pad: usize,
    /// The input with `pad` zeros past each edge.
    padded: { p: Shape | p.h() == input.h() + 2 * pad && p.w() == input.w() + 2 * pad },
    /// A patch: each input channel's `k` by `k` pixels.
    kernel: { k: Shape | k.c() == input.c() },
    /// As many pixels as there are places for the kernel in the padded
    /// input.
    output: { o: Shape | o.h() + kernel.h() == padded.h() + 1
        && o.w() + kernel.w() == padded.w() + 1 },
    weights: { m: Matrix<F> | m.rows() == output.c() && m.cols() == kernel.size() },
    b: { b: List<F> | b.len() == weights.rows() },
    dw: { d: Matrix<F> | d.rows() == weights.rows() && d.cols() == weights.cols() },
    db: { d: List<F> | d.len() == weights.rows() },
    /// Each image's patches, of the last batch.
    patches: List<Matrix<F>>,
    /// How many weights it has, biases among them.
    count: { n: usize | n == weights.rows() * weights.cols() + weights.rows() },
}

impl<F: Float> Conv2d<F> {
    /// A convolution of images of `c` channels `h` by `w` to `out` channels,
    /// by a kernel `k` by `k`, with `pad` zeros past each edge. Its weights
    /// are drawn as `Linear`'s, with `bound(c * k * k)`, row by row, then its
    /// biases. Panics unless the kernel fits in the padded image.
    export fn new(
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        rng: &mut Rng,
    ) -> { l: Conv2d<F> | l.in_pixels() == h * w && l.inputs() == c * l.in_pixels() && l.out_h() == h + 2 * pad + 1 - k && l.out_w() == w + 2 * pad + 1 - k && l.out_pixels() == l.out_h() * l.out_w() && l.outputs() == out * l.out_pixels() }
    with {alloc, panic}
    { Conv2d::make(h, w, c, out, k, pad, false, rng) }

    /// As `new`, but its weights are drawn within `he(c * k * k)`, as Kaiming
    /// He's are for a layer whose output goes through a ReLU, which keeps
    /// the values' scale from shrinking layer by layer. Its biases are
    /// `new`'s.
    export fn he(
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        rng: &mut Rng,
    ) -> { l: Conv2d<F> | l.in_pixels() == h * w && l.inputs() == c * l.in_pixels() && l.out_h() == h + 2 * pad + 1 - k && l.out_w() == w + 2 * pad + 1 - k && l.out_pixels() == l.out_h() * l.out_w() && l.outputs() == out * l.out_pixels() }
    with {alloc, panic}
    { Conv2d::make(h, w, c, out, k, pad, true, rng) }

    /// `new`'s, or `he`'s if `he`.
    fn make(
        h: usize,
        w: usize,
        c: usize,
        out: usize,
        k: usize,
        pad: usize,
        he: bool,
        rng: &mut Rng,
    ) -> { l: Conv2d<F> | l.in_pixels() == h * w && l.inputs() == c * l.in_pixels() && l.out_h() == h + 2 * pad + 1 - k && l.out_w() == w + 2 * pad + 1 - k && l.out_pixels() == l.out_h() * l.out_w() && l.outputs() == out * l.out_pixels() }
    with {alloc, panic}
    {
        let (ph, pw) = (padded(h, pad), padded(w, pad));
        if k == 0 || ph < k || pw < k {
            panic("a convolution's kernel that doesn't fit in its image");
        }
        let input = shape(h, w, c);
        let output = shape(ph - k + 1, pw - k + 1, out);
        let kernel = shape(k, k, c);
        let r = bound(kernel.size());
        let wr = if he { crate::he(kernel.size()) } else { r };
        let mut weights = Matrix::zeros(out, kernel.size());
        let ws = weights.as_mut_slice();
        for i in 0..ws.len() {
            ws[i] = uniform(rng, wr);
        }
        let mut b = List::filled(out, 0.0);
        for j in 0..out {
            b[j] = uniform(rng, r);
        }
        let Some(count) = checked_add(out * kernel.size(), out) else {
            panic("a layer with more weights than a `usize` counts");
        };
        Conv2d {
            count,
            dw: Matrix::zeros(out, kernel.size()),
            db: List::filled(out, 0.0),
            patches: List::new(),
            input,
            pad,
            padded: shape(ph, pw, c),
            kernel,
            output,
            weights,
            b,
        }
    }

    /// How many pixels a channel of an image it takes has, `h * w`.
    #[measure]
    export fn in_pixels(&self) -> usize { self.input.pixels }

    /// How many pixels a channel of an image it makes has.
    #[measure]
    export fn out_pixels(&self) -> usize { self.output.pixels }

    /// How many rows of pixels an image it makes has.
    #[measure]
    export fn out_h(&self) -> usize { self.output.h }

    /// How many pixels a row of an image it makes has.
    #[measure]
    export fn out_w(&self) -> usize { self.output.w }

    /// How many channels an image it makes has, `out`.
    #[measure]
    export fn out_channels(&self) -> usize { self.weights.rows() }

    /// Its weights, `out` by `c * k * k`: column `(ch * k + ky) * k + kx`
    /// is what channel `ch` of the pixel `ky` rows down and `kx` across in
    /// the patch is multiplied by, as PyTorch's `weight[o][ch][ky][kx]`.
    export fn weights(&self) -> { w: &Matrix<F> | w.rows() == self.out_channels() } {
        &self.weights
    }

    /// Its biases, one for each output channel.
    export fn biases(&self) -> { b: &[F] | b.len() == self.out_channels() } { self.b.as_slice() }

    /// Its weights, to change.
    export fn weights_mut(&mut self) -> &mut [F] { self.weights.as_mut_slice() }

    /// Its biases, to change.
    export fn biases_mut(&mut self) -> &mut [F] { self.b.as_mut_slice() }

    /// The gradients added up since the last `step`.
    export fn gradients(&self) -> (&Matrix<F>, &[F]) { (&self.dw, self.db.as_slice()) }

    /// `img`'s patches: a row for each weight of an output channel, a
    /// column for each output pixel.
    fn patches_of(
        &self,
        img: { s: &[F] | s.len() == self.input.size() },
    ) -> { m: Matrix<F> | m.rows() == self.kernel.size() && m.cols() == self.output.pixels() }
    with {alloc, panic}
    {
        let (input, kernel, output, pad) = (self.input, self.kernel, self.output, self.pad);
        let mut m: { m: Matrix<F> | m.rows() == kernel.size()
            && m.cols() == output.pixels() } = Matrix::zeros(kernel.size(), output.pixels());
        for ch in 0..kernel.c() {
            let plane = input.plane(img, ch);
            for ky in 0..kernel.h() {
                for kx in 0..kernel.w() {
                    let row = m.row_mut(kernel.index(ch, kernel.at(ky, kx)));
                    let Some(r) = inside(output.w(), input.w(), pad, kx) else {
                        continue;
                    };
                    for oy in 0..output.h() {
                        let y = oy + ky;
                        if y >= pad && y - pad < input.h() {
                            let src = input.line(plane, y - pad);
                            let dst = output.line_mut(row, oy);
                            let from = r.start() + kx - pad;
                            dst.slice_mut(r.start()..r.end()).copy_from_slice(src.slice(
                                from..from + (r.end() - r.start()),
                            ));
                        }
                    }
                }
            }
        }
        m
    }
}

impl<F: Float> Layer for Conv2d<F> {
    type Num = F;

    #[measure]
    fn inputs(&self) -> usize { self.input.size }

    #[measure]
    fn outputs(&self) -> usize { self.output.size }

    fn forward(
        &mut self,
        x: { x: Matrix<F> | x.cols() == self.inputs() },
    ) -> { y: Matrix<F> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let mut y = Matrix::zeros(x.rows(), self.output.size());
        self.patches.clear();
        for n in 0..x.rows() {
            let p = self.patches_of(x.row(n));
            let mut z = mul(&self.weights, &p);
            for o in 0..z.rows() {
                let bias = self.b[o];
                let row = z.row_mut(o);
                for j in 0..row.len() {
                    row[j] = row[j] + bias;
                }
            }
            let (zs, row) = (z.as_slice(), y.row_mut(n));
            row.copy_from_slice(zs);
            self.patches.push(p);
        }
        y
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<F> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<F> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        if dy.rows() != self.patches.len() {
            panic("`backward` given a batch of another size than `forward` was");
        }
        let (input, kernel, output, pad) = (self.input, self.kernel, self.output, self.pad);
        let wt = self.weights.transpose();
        let mut dx: { d: Matrix<F> | d.rows() == dy.rows()
            && d.cols() == input.size() } = Matrix::zeros(dy.rows(), input.size());
        for n in 0..dy.rows() {
            let g: { g: Matrix<F> | g.rows() == output.c()
                && g.cols() == output.pixels() } = Matrix::from_list(
                output.c(),
                output.pixels(),
                List::from_slice(dy.row(n)),
            );
            let p = &self.patches[n];
            if p.rows() != kernel.size() || p.cols() != output.pixels() {
                panic("patches of another size");
            }
            gradients_of(&mut self.dw, self.db.as_mut_slice(), &g, p);
            // The patches' gradient, wᵀ g, added back where each came from.
            let dp = mul(&wt, &g);
            let img = dx.row_mut(n);
            for ch in 0..kernel.c() {
                let plane = input.plane_mut(img, ch);
                for ky in 0..kernel.h() {
                    for kx in 0..kernel.w() {
                        let row = dp.row(kernel.index(ch, kernel.at(ky, kx)));
                        let Some(r) = inside(output.w(), input.w(), pad, kx) else {
                            continue;
                        };
                        for oy in 0..output.h() {
                            let y = oy + ky;
                            if y >= pad && y - pad < input.h() {
                                let src = output.line(row, oy);
                                let dst = input.line_mut(plane, y - pad);
                                let to = r.start() + kx - pad;
                                add(
                                    dst.slice_mut(to..to + (r.end() - r.start())),
                                    src.slice(r.start()..r.end()),
                                );
                            }
                        }
                    }
                }
            }
        }
        dx
    }

    fn learn(&mut self, dy: { dy: Matrix<F> | dy.cols() == self.outputs() }) with {alloc, panic} {
        if dy.rows() != self.patches.len() {
            panic("`learn` given a batch of another size than `forward` was");
        }
        let (kernel, output) = (self.kernel, self.output);
        for n in 0..dy.rows() {
            let g: { g: Matrix<F> | g.rows() == output.c()
                && g.cols() == output.pixels() } = Matrix::from_list(
                output.c(),
                output.pixels(),
                List::from_slice(dy.row(n)),
            );
            let p = &self.patches[n];
            if p.rows() != kernel.size() || p.cols() != output.pixels() {
                panic("patches of another size");
            }
            gradients_of(&mut self.dw, self.db.as_mut_slice(), &g, p);
        }
    }

    fn step(&mut self, rate: F) {
        let down = -rate;
        matrix::axpy(self.weights.as_mut_slice(), down, self.dw.as_slice());
        matrix::axpy(self.b.as_mut_slice(), down, self.db.as_slice());
        zero(self.dw.as_mut_slice());
        zero(self.db.as_mut_slice());
    }

    /// Its weights row by row, then its biases.
    #[measure]
    fn parameters(&self) -> usize { self.count }

    fn save(&self, to: &mut List<F>) with alloc {
        to.extend_from_slice(self.weights.as_slice());
        to.extend_from_slice(self.b.as_slice());
    }

    fn load(&mut self, from: { w: &[F] | w.len() == self.parameters() }) {
        let n = self.weights.rows() * self.weights.cols();
        self.weights.as_mut_slice().copy_from_slice(from.slice(0..n));
        self.b.as_mut_slice().copy_from_slice(from.slice(n..from.len()));
    }

    fn take_gradients(&mut self, to: &mut List<F>) with alloc {
        to.extend_from_slice(self.dw.as_slice());
        to.extend_from_slice(self.db.as_slice());
        zero(self.dw.as_mut_slice());
        zero(self.db.as_mut_slice());
    }
}

/// The greatest of each 2 by 2 pixels, channel by channel: an image `h` by
/// `w` becomes `h / 2` by `w / 2`, a last odd row or column left out. Of
/// several greatest, the first in the order (0, 0), (0, 1), (1, 0), (1, 1)
/// is the one whose gradient is `dy`; the others' is 0.
#[derive(Discard)]
export struct MaxPool2d<F> {
    input: Shape,
    output: { o: Shape | o.c() == input.c() && 2 * o.h() <= input.h() && 2 * o.w() <= input.w() },
    /// Where in its image each output of the last batch came from.
    from: List<usize>,
    batch: usize,
}

impl<F: Float> MaxPool2d<F> {
    /// Pooling of images of `c` channels `h` by `w`.
    export fn new(
        h: usize,
        w: usize,
        c: usize,
    ) -> { p: MaxPool2d<F> | p.in_pixels() == h * w && p.inputs() == c * p.in_pixels() && p.out_pixels() == h / 2 * (w / 2) && p.outputs() == c * p.out_pixels() }
    with panic
    {
        MaxPool2d {
            input: shape(h, w, c),
            output: shape(h / 2, w / 2, c),
            from: List::new(),
            batch: 0,
        }
    }

    /// How many pixels a channel of an image it takes has, `h * w`.
    #[measure]
    export fn in_pixels(&self) -> usize { self.input.pixels }

    /// How many pixels a channel of an image it makes has, `(h / 2) * (w /
    /// 2)`.
    #[measure]
    export fn out_pixels(&self) -> usize { self.output.pixels }
}

impl<F: Float> Layer for MaxPool2d<F> {
    type Num = F;

    #[measure]
    fn inputs(&self) -> usize { self.input.size }

    #[measure]
    fn outputs(&self) -> usize { self.output.size }

    fn forward(
        &mut self,
        x: { x: Matrix<F> | x.cols() == self.inputs() },
    ) -> { y: Matrix<F> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let (input, output) = (self.input, self.output);
        let mut y = Matrix::zeros(x.rows(), output.size());
        self.from.clear();
        for n in 0..x.rows() {
            let img = x.row(n);
            let out = y.row_mut(n);
            for ch in 0..output.c() {
                let plane = input.plane(img, ch);
                let dst = output.plane_mut(out, ch);
                for oy in 0..output.h() {
                    for ox in 0..output.w() {
                        let p01 = input.at(2 * oy, 2 * ox + 1);
                        let p10 = input.at(2 * oy + 1, 2 * ox);
                        let p11 = input.at(2 * oy + 1, 2 * ox + 1);
                        let mut best: { b: usize | b < input.pixels() } = input.at(2 * oy, 2 * ox);
                        if plane[p01] > plane[best] {
                            best = p01;
                        }
                        if plane[p10] > plane[best] {
                            best = p10;
                        }
                        if plane[p11] > plane[best] {
                            best = p11;
                        }
                        dst[output.at(oy, ox)] = plane[best];
                        self.from.push(input.index(ch, best));
                    }
                }
            }
        }
        self.batch = x.rows();
        y
    }

    fn backward(
        &mut self,
        dy: { dy: Matrix<F> | dy.cols() == self.outputs() },
    ) -> { dx: Matrix<F> | dx.rows() == dy.rows() && dx.cols() == old(self.inputs()) }
    with {alloc, panic}
    {
        if dy.rows() != self.batch {
            panic("`backward` given a batch of another size than `forward` was");
        }
        let mut dx = Matrix::zeros(dy.rows(), self.input.size());
        let mut i: usize = 0;
        for n in 0..dy.rows() {
            let g = dy.row(n);
            let img = dx.row_mut(n);
            for o in 0..g.len() {
                if i >= self.from.len() {
                    panic("`backward` given a batch of another size than `forward` was");
                }
                let at = self.from[i];
                if at >= img.len() {
                    panic("a pooled value from past its image");
                }
                img[at] = g[o];
                i = i + 1;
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

/// Each channel's mean over the image: an image of `c` channels becomes `c`
/// values, each the sum of its channel's pixels, in order from 0, over `h *
/// w`. Its gradient is `dy` over `h * w` at every pixel.
#[derive(Discard)]
export struct MeanPool<F> { input: Shape }

impl<F: Float> MeanPool<F> {
    /// The mean of each channel of images of `c` channels `h` by `w`.
    export fn new(
        h: usize,
        w: usize,
        c: usize,
    ) -> { p: MeanPool<F> | p.pixels() == h * w && p.inputs() == c * p.pixels() && p.outputs() == c }
    with panic
    { MeanPool { input: shape(h, w, c) } }

    /// How many pixels a channel of an image it takes has, `h * w`.
    #[measure]
    export fn pixels(&self) -> usize { self.input.pixels }
}

impl<F: Float> Layer for MeanPool<F> {
    type Num = F;

    #[measure]
    fn inputs(&self) -> usize { self.input.size }

    #[measure]
    fn outputs(&self) -> usize { self.input.c }

    fn forward(
        &mut self,
        x: { x: Matrix<F> | x.cols() == self.inputs() },
    ) -> { y: Matrix<F> | y.rows() == x.rows() && y.cols() == old(self.outputs()) }
    with {alloc, panic}
    {
        let input = self.input;
        let count = F::nearest(input.pixels());
        let mut y = Matrix::zeros(x.rows(), input.c());
        for n in 0..x.rows() {
            let img = x.row(n);
            let out = y.row_mut(n);
            for ch in 0..out.len() {
                let plane = input.plane(img, ch);
                let mut s = 0.0;
                for p in 0..plane.len() {
                    s = s + plane[p];
                }
                out[ch] = s / count;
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
        let input = self.input;
        let count = F::nearest(input.pixels());
        let mut dx = Matrix::zeros(dy.rows(), input.size());
        for n in 0..dy.rows() {
            let g = dy.row(n);
            let img = dx.row_mut(n);
            for ch in 0..g.len() {
                let v = g[ch] / count;
                let plane = input.plane_mut(img, ch);
                for p in 0..plane.len() {
                    plane[p] = v;
                }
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
