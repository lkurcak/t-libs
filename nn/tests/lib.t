//! Uses the layers as a dependent would. Each layer's backward pass is
//! checked against central differences of its forward one, in `f64`: the
//! loss is `Σ y[i] r[i]` for a random `r`, so its gradient with respect to
//! `y` is `r`, and `backward(r)` must be its gradient with respect to the
//! input, as `(loss(x + h) - loss(x - h)) / 2h` measures it, and the
//! gradients a layer keeps must be its gradient with respect to each
//! weight. `t test nn/tests/lib.t` runs each test.

use matrix::Matrix;
use nn::conv::{Conv2d, MaxPool2d, MeanPool};
use nn::dense::{Linear, Relu};
use nn::loss::{policy_gradient, softmax_cross_entropy, squared_error};
use nn::optim::Adam;
use nn::{Layer, Residual, Seq, uniform};
use rand::Rng;

/// A matrix `rows` by `cols` of values from -1 to 1.
fn random(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
) -> { m: Matrix<f64> | m.rows() == rows && m.cols() == cols } {
    let mut m = Matrix::zeros(rows, cols);
    let s = m.as_mut_slice();
    for i in 0..s.len() {
        s[i] = uniform(rng, 1.0);
    }
    m
}

/// `Σ y[i] r[i]`, in order.
fn loss(y: &Matrix<f64>, r: &Matrix<f64>) -> f64 {
    let (a, b) = (y.as_slice(), r.as_slice());
    assert(a.len() == b.len());
    let mut s = 0.0;
    for i in 0..a.len() {
        if i < b.len() {
            s = s + a[i] * b[i];
        }
    }
    s
}

/// Whether `a` and `b` agree within a millionth, relative to the greater of
/// them and 1.
fn close(a: f64, b: f64) -> bool {
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= 1e-6 * scale
}

const H: f64 = 1e-6;

/// `s[i]`, which must be there.
fn at(s: &[f64], i: usize) -> f64 {
    match s.get(i) {
        Some(v) => *v,
        None => panic("past the end"),
    }
}

/// Adds `d` to `s[i]`, which must be there.
fn nudge(s: &mut [f64], i: usize, d: f64) {
    match s.get_mut(i) {
        Some(v) => *v = *v + d,
        None => panic("past the end"),
    }
}

/// Checks what `layer.backward` gives against central differences, at a
/// random batch of `rows`, and gives the `r` it used and the batch.
fn check_input<L: Layer<Num = f64>>(
    layer: &mut L,
    rows: usize,
    rng: &mut Rng,
) -> (Matrix<f64>, Matrix<f64>) {
    let x = random(rng, rows, layer.inputs());
    let y = layer.forward(x.copy());
    let r = random(rng, rows, y.cols());
    let dx = layer.backward(r.copy());
    let n = x.as_slice().len();
    assert(dx.as_slice().len() == n);
    for i in 0..n {
        let mut up = x.copy();
        let mut down = x.copy();
        nudge(up.as_mut_slice(), i, H);
        nudge(down.as_mut_slice(), i, -H);
        if up.cols() != layer.inputs() {
            panic("another width");
        }
        let fu = loss(&layer.forward(up), &r);
        if down.cols() != layer.inputs() {
            panic("another width");
        }
        let fd = loss(&layer.forward(down), &r);
        let want = (fu - fd) / (2.0 * H);
        let got = at(dx.as_slice(), i);
        if !close(want, got) {
            panic(alloc::string::String::of(
                &f"input {i}: backward gives {got}, differences {want}",
            ).as_str());
        }
    }
    (x, r)
}

/// Checks a layer's weights' gradients, `grads` after one backward pass at
/// `x` with `r`, against central differences of the loss in each weight,
/// which `weights` gives to change.
fn check_weights<L: Layer<Num = f64>>(
    layer: &mut L,
    x: &Matrix<f64>,
    r: &Matrix<f64>,
    grads: &[f64],
    which: fn(&mut L) -> &mut [f64],
) {
    for i in 0..grads.len() {
        nudge(which(layer), i, H);
        if x.cols() != layer.inputs() {
            panic("another width");
        }
        let fu = loss(&layer.forward(x.copy()), r);
        nudge(which(layer), i, -2.0 * H);
        if x.cols() != layer.inputs() {
            panic("another width");
        }
        let fd = loss(&layer.forward(x.copy()), r);
        nudge(which(layer), i, H);
        let want = (fu - fd) / (2.0 * H);
        if !close(want, grads[i]) {
            panic(alloc::string::String::of(
                &f"weight {i}: backward gives {grads[i]}, differences {want}",
            ).as_str());
        }
    }
}

/// A Linear's weights.
fn linear_w(l: &mut Linear<f64>) -> &mut [f64] { l.weights_mut() }

/// A Linear's biases.
fn linear_b(l: &mut Linear<f64>) -> &mut [f64] { l.biases_mut() }

/// A Conv2d's weights.
fn conv_w(l: &mut Conv2d<f64>) -> &mut [f64] { l.weights_mut() }

/// A Conv2d's biases.
fn conv_b(l: &mut Conv2d<f64>) -> &mut [f64] { l.biases_mut() }

#[test]
fn linear_gradients() {
    let mut rng = Rng::new(1);
    let mut l = Linear::new(5, 3, &mut rng);
    let (x, r) = check_input(&mut l, 4, &mut rng);
    let (dw, db) = l.gradients();
    let (dw, db) = (
        Matrix::from_list(dw.rows(), dw.cols(), alloc::list::List::from_slice(dw.as_slice())),
        alloc::list::List::from_slice(db),
    );
    check_weights(&mut l, &x, &r, dw.as_slice(), linear_w);
    check_weights(&mut l, &x, &r, db.as_slice(), linear_b);
}

#[test]
fn relu_gradients() {
    let mut rng = Rng::new(2);
    let mut l: Relu<f64> = Relu::new(7);
    let _ = check_input(&mut l, 3, &mut rng);
}

#[test]
fn conv_gradients() {
    let mut rng = Rng::new(3);
    // Padded, a kernel of 3, 2 channels to 3, an image 5 high and 4 wide.
    let mut l = Conv2d::new(5, 4, 2, 3, 3, 1, &mut rng);
    let (x, r) = check_input(&mut l, 2, &mut rng);
    let (dw, db) = l.gradients();
    let (dw, db) = (
        alloc::list::List::from_slice(dw.as_slice()),
        alloc::list::List::from_slice(db),
    );
    check_weights(&mut l, &x, &r, dw.as_slice(), conv_w);
    check_weights(&mut l, &x, &r, db.as_slice(), conv_b);
}

#[test]
fn conv_unpadded_gradients() {
    let mut rng = Rng::new(4);
    // A kernel of 2 past no padding, and one wider than the padding.
    let mut l = Conv2d::new(4, 5, 3, 2, 2, 0, &mut rng);
    let _ = check_input(&mut l, 2, &mut rng);
    let mut m = Conv2d::new(3, 3, 1, 2, 3, 2, &mut rng);
    let _ = check_input(&mut m, 2, &mut rng);
}

#[test]
fn pool_gradients() {
    let mut rng = Rng::new(5);
    // Odd sides: the last row and column are left out.
    let mut p: MaxPool2d<f64> = MaxPool2d::new(5, 4, 3);
    let _ = check_input(&mut p, 2, &mut rng);
    let mut m: MeanPool<f64> = MeanPool::new(3, 4, 2);
    let _ = check_input(&mut m, 2, &mut rng);
}

#[test]
fn residual_and_seq_gradients() {
    let mut rng = Rng::new(6);
    let a = Conv2d::new(4, 4, 2, 2, 3, 1, &mut rng);
    let b = Conv2d::new(4, 4, 2, 2, 3, 1, &mut rng);
    let block = Residual::new(Seq::new(a, Seq::new(Relu::new(32), b)));
    let mut net = Seq::new(block, Seq::new(MeanPool::new(4, 4, 2), Linear::new(2, 3, &mut rng)));
    let _ = check_input(&mut net, 3, &mut rng);
}

/// Whether `a` and `b` hold the same values, to the bit.
fn same(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].to_bits() != at(b, i).to_bits() {
            return false;
        }
    }
    true
}

/// `learn` leaves the weights' gradients as `backward` does.
#[test]
fn learn_is_backward() {
    let mut rng = Rng::new(7);
    let mut a = Conv2d::new(4, 4, 1, 2, 3, 1, &mut rng);
    let mut rng = Rng::new(7);
    let mut b = Conv2d::new(4, 4, 1, 2, 3, 1, &mut rng);
    let x = random(&mut rng, 2, 16);
    let r = random(&mut rng, 2, 32);
    let _ = a.forward(x.copy());
    let _ = b.forward(x.copy());
    let _ = a.backward(r.copy());
    b.learn(r);
    assert(same(a.gradients().0.as_slice(), b.gradients().0.as_slice()));
    assert(same(a.gradients().1, b.gradients().1));
}

/// The softmax cross-entropy's gradient, against central differences of
/// its loss over the batch's rows, `rows` times the mean.
#[test]
fn softmax_gradient() {
    let mut rng = Rng::new(8);
    let z = random(&mut rng, 3, 4);
    let labels: [u8; 3] = [2, 0, 3];
    let (_, d) = softmax_cross_entropy(&z, &labels);
    for i in 0..12 {
        let mut up = z.copy();
        let mut down = z.copy();
        nudge(up.as_mut_slice(), i, H);
        nudge(down.as_mut_slice(), i, -H);
        let (fu, _) = softmax_cross_entropy(&up, &labels);
        let (fd, _) = softmax_cross_entropy(&down, &labels);
        let want = (fu - fd) / (2.0 * H) / 3.0;
        assert(close(want, at(d.as_slice(), i)));
    }
}

/// A convolution against the sum it stands for, written out.
#[test]
fn conv_is_the_sum() {
    let mut rng = Rng::new(9);
    let (h, w, c, out, k, pad) = (4, 3, 2, 3, 3, 1);
    let mut l = Conv2d::new(h, w, c, out, k, pad, &mut rng);
    let x = random(&mut rng, 1, h * w * c);
    if x.cols() != l.inputs() {
        panic("another width");
    }
    let y = l.forward(x.copy());
    let (wt, b) = (l.weights(), l.biases());
    for o in 0..out {
        for oy in 0..h {
            for ox in 0..w {
                let mut s = at(b, o);
                for ch in 0..c {
                    for ky in 0..k {
                        for kx in 0..k {
                            let (yy, xx) = (oy + ky, ox + kx);
                            if yy >= pad && yy - pad < h && xx >= pad && xx - pad < w {
                                let v = at(x.as_slice(), (ch * h + yy - pad) * w + xx - pad);
                                s = s
                                    + at(wt.as_slice(), o * c * k * k + (ch * k + ky) * k + kx) * v;
                            }
                        }
                    }
                }
                let got = at(y.as_slice(), (o * h + oy) * w + ox);
                assert(close(s, got));
            }
        }
    }
}

/// The policy gradient's loss and gradient, against central differences
/// of its loss over the rows, `rows` times the mean, with an entropy bonus
/// and an action that can't be taken, whose gradient is 0.
#[test]
fn policy_gradient_gradient() {
    let mut rng = Rng::new(9);
    let mut z = random(&mut rng, 3, 4);
    // Row 1's last action can't be taken.
    nudge(z.as_mut_slice(), 7, -f64::infinity());
    let actions: [u8; 3] = [2, 0, 3];
    let advantages: [f64; 3] = [1.5, -0.5, 0.25];
    let (_, d) = policy_gradient(&z, &actions, &advantages, 0.1);
    assert(at(d.as_slice(), 7) == 0.0);
    for i in 0..12 {
        if i != 7 {
            let mut up = z.copy();
            let mut down = z.copy();
            nudge(up.as_mut_slice(), i, H);
            nudge(down.as_mut_slice(), i, -H);
            let (fu, _) = policy_gradient(&up, &actions, &advantages, 0.1);
            let (fd, _) = policy_gradient(&down, &actions, &advantages, 0.1);
            let want = (fu - fd) / (2.0 * H) / 3.0;
            assert(close(want, at(d.as_slice(), i)));
        }
    }
}

/// Half the squared error's gradient, against central differences.
#[test]
fn squared_error_gradient() {
    let mut rng = Rng::new(10);
    let y = random(&mut rng, 3, 2);
    let t = random(&mut rng, 3, 2);
    let (_, d) = squared_error(&y, &t);
    for i in 0..6 {
        let mut up = y.copy();
        let mut down = y.copy();
        nudge(up.as_mut_slice(), i, H);
        nudge(down.as_mut_slice(), i, -H);
        let (fu, _) = squared_error(&up, &t);
        let (fd, _) = squared_error(&down, &t);
        let want = (fu - fd) / (2.0 * H) / 3.0;
        assert(close(want, at(d.as_slice(), i)));
    }
}

/// A small model: a convolution, then two dense layers.
fn model(
    rng: &mut Rng,
) -> Seq<f64, Conv2d<f64>, Seq<f64, Relu<f64>, Seq<f64, MeanPool<f64>, Linear<f64>>>> {
    let conv = Conv2d::new(4, 4, 1, 2, 3, 1, rng);
    Seq::new(
        conv,
        Seq::new(Relu::new(32), Seq::new(MeanPool::new(4, 4, 2), Linear::new(2, 3, rng))),
    )
}

/// `save` gives every weight, `load` takes them back, and a model given
/// another's weights computes what it does, to the bit.
#[test]
fn save_and_load() {
    let mut rng = Rng::new(11);
    let mut a = model(&mut rng);
    let mut b = model(&mut rng);
    // 2 * 9 + 2 for the convolution, 2 * 3 + 3 for the last layer.
    assert_eq(&a.parameters(), &29);
    let mut w = alloc::list::List::new();
    a.save(&mut w);
    assert_eq(&w.len(), &29);
    let x = random(&mut rng, 2, 16);
    if x.cols() != a.inputs() || x.cols() != b.inputs() {
        panic("another width");
    }
    let ya = a.forward(x.copy());
    let yb = b.forward(x.copy());
    assert(!same(ya.as_slice(), yb.as_slice()));
    if w.len() != b.parameters() {
        panic("another size");
    }
    b.load(w.as_slice());
    let yb = b.forward(x);
    assert(same(ya.as_slice(), yb.as_slice()));
    let mut v = alloc::list::List::new();
    b.save(&mut v);
    assert(same(w.as_slice(), v.as_slice()));
}

/// `take_gradients` gives what `backward` added up, in `save`'s order, and
/// leaves 0.
#[test]
fn take_gradients() {
    let mut rng = Rng::new(12);
    let mut l = Linear::new(3, 2, &mut rng);
    let x = random(&mut rng, 4, 3);
    let r = random(&mut rng, 4, 2);
    let _ = l.forward(x);
    let _ = l.backward(r);
    let (dw, db) = l.gradients();
    let mut want = alloc::list::List::from_slice(dw.as_slice());
    want.extend_from_slice(db);
    let mut g = alloc::list::List::new();
    l.take_gradients(&mut g);
    assert(same(g.as_slice(), want.as_slice()));
    let mut again = alloc::list::List::new();
    l.take_gradients(&mut again);
    for i in 0..again.len() {
        assert(again[i] == 0.0);
    }
}

/// Adam's first step moves each weight `rate` against its gradient's sign,
/// near enough: its means are then the gradient and its square.
#[test]
fn adam_first_step() {
    let mut rng = Rng::new(13);
    let mut l = Linear::new(3, 2, &mut rng);
    let mut before = alloc::list::List::new();
    l.save(&mut before);
    let x = random(&mut rng, 4, 3);
    let r = random(&mut rng, 4, 2);
    let _ = l.forward(x);
    let _ = l.backward(r);
    let (dw, db) = l.gradients();
    let mut g = alloc::list::List::from_slice(dw.as_slice());
    g.extend_from_slice(db);
    let mut adam = Adam::new(0.01);
    adam.step(&mut l);
    let mut after = alloc::list::List::new();
    l.save(&mut after);
    assert_eq(&after.len(), &g.len());
    for i in 0..g.len() {
        let moved = at(after.as_slice(), i) - at(before.as_slice(), i);
        let want = if g[i] > 0.0 { -0.01 } else { 0.01 };
        assert((moved - want).abs() < 1e-6);
    }
}
