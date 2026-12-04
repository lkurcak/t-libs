//! Trains the same models, from the same weights, on the same batches, with
//! `nn` on the CPU and with `nn_gpu` on the GPU, and checks every value is
//! the same to the bit: each layer's output, the loss and its gradient, the
//! gradient of each layer's input, and the weights after each step. They
//! need an NVIDIA GPU and its driver, so CI, which has neither, only checks
//! them: `t test nn_gpu/tests/lib.t` runs them.

use alloc::list::List;
use cuda::{Context, Device, Error};
use matrix::Matrix as Host;
use nn::Layer as CpuLayer;
use nn_gpu::conv::{Conv2d, MaxPool2d, MeanPool};
use nn_gpu::dense::{Linear, Relu};
use nn_gpu::loss::softmax_cross_entropy;
use nn_gpu::{Gpu, Labels, Layer, Matrix, Residual, Seq};
use rand::Rng;

/// A matrix `rows` by `cols` of values from -1 to 1.
fn random(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
) -> { m: Host<f32> | m.rows() == rows && m.cols() == cols } {
    let mut m = Host::zeros(rows, cols);
    let s = m.as_mut_slice();
    for i in 0..s.len() {
        s[i] = nn::uniform(rng, 1.0);
    }
    m
}

/// A matrix `rows` by `cols` of values from -1, -0.5, -0, 0, 0.5 and 1,
/// so a 2 by 2 square often has several greatest, and a sum is often 0.
fn coarse(
    rng: &mut Rng,
    rows: usize,
    cols: usize,
) -> { m: Host<f32> | m.rows() == rows && m.cols() == cols } {
    let mut m = Host::zeros(rows, cols);
    let s = m.as_mut_slice();
    let values = [-1.0f32, -0.5, -0.0, 0.0, 0.5, 1.0];
    for i in 0..s.len() {
        s[i] = values[rng.below(6)];
    }
    m
}

/// Whether `a` and `b` are the same, to the bit.
fn same(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if a[i].to_bits() != b[i].to_bits() {
            return false;
        }
    }
    true
}

/// Trains `cpu` and `gpu`, the same model from the same weights, a step of
/// 0.1 on a random batch of each of `batches` rows, `coarse` ones if
/// `coarse`; and whether every value each gives is the other's.
fn agree<'g, C: CpuLayer<Num = f32>, G: Layer<Batch = Matrix<'g>>>(
    gpu: &'g Gpu<'g>,
    cpu_net: &mut C,
    gpu_net: &mut G,
    rng: &mut Rng,
    batches: &[usize],
    coarse_values: bool,
) -> Result<bool, Error> with {alloc, panic} {
    let classes = cpu_net.outputs();
    if cpu_net.inputs() != gpu_net.inputs() || classes != gpu_net.outputs() || classes == 0 {
        return Ok(false);
    }
    if classes > 256 {
        return Ok(false);
    }
    for b in 0..batches.len() {
        let rows = batches[b];
        let x = if coarse_values {
            coarse(rng, rows, cpu_net.inputs())
        } else {
            random(rng, rows, cpu_net.inputs())
        };
        let mut labels = List::filled(rows, 0u8);
        for r in 0..rows {
            labels[r] = rng.below(classes) as u8;
        }
        let gx = Matrix::from_host(gpu, &x)?;
        let y = cpu_net.forward(x);
        let gy = gpu_net.forward(gx)?;
        if !same(gy.to_host()?.as_slice(), y.as_slice()) {
            return Ok(false);
        }
        let (loss, dz) = nn::loss::softmax_cross_entropy(&y, labels.as_slice());
        let gl = Labels::new(gpu, labels.as_slice(), classes)?;
        let (gloss, gdz) = softmax_cross_entropy(&gy, &gl)?;
        if gloss.value()?.to_bits() != loss.to_bits()
            || !same(gdz.to_host()?.as_slice(), dz.as_slice())
        {
            return Ok(false);
        }
        let dx = cpu_net.backward(dz.copy());
        let gdx = gpu_net.backward(gdz.copy()?)?;
        if !same(gdx.to_host()?.as_slice(), dx.as_slice()) {
            return Ok(false);
        }
        // The first batch's gradients twice, added up, before a step.
        if b == 0 {
            cpu_net.learn(dz);
            gpu_net.learn(gdz)?;
        }
        cpu_net.step(0.1);
        gpu_net.step(0.1)?;
        let (mut w, mut gw) = (List::new(), List::new());
        cpu_net.save(&mut w);
        gpu_net.save(&mut gw)?;
        if !same(gw.as_slice(), w.as_slice()) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[test]
fn linear() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let (mut a, mut b) = (Rng::new(1), Rng::new(1));
    let mut cpu_net: nn::dense::Linear<f32> = nn::dense::Linear::new(20, 7, &mut a);
    let mut gpu_net = Linear::new(&gpu, 20, 7, &mut b)?;
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [5usize, 3, 5, 1].as_slice(), false)?);
    Ok(())
}

#[test]
fn a_perceptron() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let (mut a, mut b) = (Rng::new(2), Rng::new(2));
    let mut cpu_net = nn::Seq::new(
        nn::dense::Linear::new(30, 16, &mut a),
        nn::Seq::new(nn::dense::Relu::new(16), nn::dense::Linear::new(16, 5, &mut a)),
    );
    let mut gpu_net = Seq::new(
        Linear::new(&gpu, 30, 16, &mut b)?,
        Seq::new(Relu::new(&gpu, 16)?, Linear::new(&gpu, 16, 5, &mut b)?),
    );
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [8usize, 8, 3].as_slice(), false)?);
    Ok(())
}

#[test]
fn a_lenet() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let (mut a, mut b) = (Rng::new(3), Rng::new(3));
    // 12 by 12 by 1, to 12 by 12 by 4, 6 by 6 by 4, 4 by 4 by 6, 2 by 2 by
    // 6, then 5.
    let mut cpu_net = nn::Seq::new(
        nn::conv::Conv2d::new(12, 12, 1, 4, 5, 2, &mut a),
        nn::Seq::new(
            nn::dense::Relu::new(576),
            nn::Seq::new(
                nn::conv::MaxPool2d::new(12, 12, 4),
                nn::Seq::new(
                    nn::conv::Conv2d::new(6, 6, 4, 6, 3, 0, &mut a),
                    nn::Seq::new(
                        nn::dense::Relu::new(96),
                        nn::Seq::new(
                            nn::conv::MaxPool2d::new(4, 4, 6),
                            nn::dense::Linear::new(24, 5, &mut a),
                        ),
                    ),
                ),
            ),
        ),
    );
    let mut gpu_net = Seq::new(
        Conv2d::new(&gpu, 12, 12, 1, 4, 5, 2, &mut b)?,
        Seq::new(
            Relu::new(&gpu, 576)?,
            Seq::new(
                MaxPool2d::new(&gpu, 12, 12, 4)?,
                Seq::new(
                    Conv2d::new(&gpu, 6, 6, 4, 6, 3, 0, &mut b)?,
                    Seq::new(
                        Relu::new(&gpu, 96)?,
                        Seq::new(MaxPool2d::new(&gpu, 4, 4, 6)?, Linear::new(&gpu, 24, 5, &mut b)?),
                    ),
                ),
            ),
        ),
    );
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [4usize, 4, 2].as_slice(), false)?);
    Ok(())
}

#[test]
fn a_residual_net() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let (mut a, mut b) = (Rng::new(4), Rng::new(4));
    // 7 by 7 by 1 to 7 by 7 by 4, a residual block of two, each channel's
    // mean, then 3.
    let mut cpu_net = nn::Seq::new(
        nn::conv::Conv2d::he(7, 7, 1, 4, 3, 1, &mut a),
        nn::Seq::new(
            nn::dense::Relu::new(196),
            nn::Seq::new(
                nn::Residual::new(nn::Seq::new(
                    nn::conv::Conv2d::he(7, 7, 4, 4, 3, 1, &mut a),
                    nn::Seq::new(
                        nn::dense::Relu::new(196),
                        nn::conv::Conv2d::he(7, 7, 4, 4, 3, 1, &mut a),
                    ),
                )),
                nn::Seq::new(
                    nn::dense::Relu::new(196),
                    nn::Seq::new(
                        nn::conv::MeanPool::new(7, 7, 4),
                        nn::dense::Linear::new(4, 3, &mut a),
                    ),
                ),
            ),
        ),
    );
    let mut gpu_net = Seq::new(
        Conv2d::he(&gpu, 7, 7, 1, 4, 3, 1, &mut b)?,
        Seq::new(
            Relu::new(&gpu, 196)?,
            Seq::new(
                Residual::new(Seq::new(
                    Conv2d::he(&gpu, 7, 7, 4, 4, 3, 1, &mut b)?,
                    Seq::new(Relu::new(&gpu, 196)?, Conv2d::he(&gpu, 7, 7, 4, 4, 3, 1, &mut b)?),
                )),
                Seq::new(
                    Relu::new(&gpu, 196)?,
                    Seq::new(MeanPool::new(&gpu, 7, 7, 4), Linear::new(&gpu, 4, 3, &mut b)?),
                ),
            ),
        ),
    );
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [3usize, 5, 3].as_slice(), false)?);
    Ok(())
}

#[test]
fn odd_images_pool() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let (mut a, mut b) = (Rng::new(5), Rng::new(5));
    // 5 by 7 by 2, pooled to 2 by 3 by 2: a last row and column left out.
    let mut cpu_net = nn::Seq::new(
        nn::conv::MaxPool2d::new(5, 7, 2),
        nn::dense::Linear::new(12, 4, &mut a),
    );
    let mut gpu_net = Seq::new(MaxPool2d::new(&gpu, 5, 7, 2)?, Linear::new(&gpu, 12, 4, &mut b)?);
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [6usize, 2].as_slice(), false)?);
    Ok(())
}

#[test]
fn ties_and_zeros() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let (mut a, mut b) = (Rng::new(7), Rng::new(7));
    // 6 by 6 by 2 pooled to 3 by 3 by 2, each channel's mean, then 3: the
    // pool's ties go to the first, a mean of zeros is 0, and of -0s too.
    let mut cpu_net = nn::Seq::new(
        nn::conv::MaxPool2d::new(6, 6, 2),
        nn::Seq::new(nn::conv::MeanPool::new(3, 3, 2), nn::dense::Linear::new(2, 3, &mut a)),
    );
    let mut gpu_net = Seq::new(
        MaxPool2d::new(&gpu, 6, 6, 2)?,
        Seq::new(MeanPool::new(&gpu, 3, 3, 2), Linear::new(&gpu, 2, 3, &mut b)?),
    );
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [16usize, 16, 16].as_slice(), true)?);
    // A ReLU's output, compared to the bit: 0 for what isn't more than 0,
    // not -0.
    let (mut a, mut b) = (Rng::new(8), Rng::new(8));
    let mut cpu_net = nn::Seq::new(nn::dense::Linear::new(6, 4, &mut a), nn::dense::Relu::new(4));
    let mut gpu_net = Seq::new(Linear::new(&gpu, 6, 4, &mut b)?, Relu::new(&gpu, 4)?);
    assert(agree(&gpu, &mut cpu_net, &mut gpu_net, &mut a, [16usize].as_slice(), true)?);
    // An image of -0s: its mean is 0, as `0.0 + -0.0` is.
    let mut minus: nn::conv::MeanPool<f32> = nn::conv::MeanPool::new(1, 2, 1);
    let mut g_minus = MeanPool::new(&gpu, 1, 2, 1);
    let x = Host::filled(1, 2, -0.0f32);
    let gx = Matrix::from_host(&gpu, &x)?;
    let y = minus.forward(x);
    let gy = g_minus.forward(gx)?;
    assert(same(gy.to_host()?.as_slice(), y.as_slice()));
    Ok(())
}

#[test]
fn rows_are_selected() -> Result<(), Error> {
    let ctx = Context::new(Device::get(0)?)?;
    let module = nn_gpu::kernels(&ctx)?;
    let gpu = Gpu::new(&ctx, &module)?;
    let mut rng = Rng::new(6);
    let x = random(&mut rng, 10, 3);
    let gx = Matrix::from_host(&gpu, &x)?;
    let which = [7u32, 0, 9, 9, 2];
    let rows = nn_gpu::rows(&gpu, which.as_slice())?;
    let picked = gx.select(&rows, 1, 4)?.to_host()?;
    assert(picked.rows() == 3);
    assert(
        same(picked.row(0), x.row(0))
            && same(picked.row(1), x.row(9))
            && same(picked.row(2), x.row(9)),
    );
    let labels = Labels::new(&gpu, [0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9].as_slice(), 10)?;
    let l = labels.select(&gpu, &rows, 0, 5)?;
    assert(l.len() == 5 && l.classes() == 10);
    Ok(())
}
