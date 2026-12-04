//! Losses on a GPU, as `nn::loss`'s.

use core::num::checked_add;
use cuda::{Arg, Buffer, Error};

use crate::{Gpu, Labels, Matrix, Shaped, dim, split};

/// A batch's loss, in the GPU's memory until it's read.
#[derive(Discard)]
export struct Loss<'g> { data: { d: Buffer<'g, f32> | d.len() == 1 } }

impl<'g> Loss<'g> {
    /// Its value, once what's launched before has ended.
    export fn value(&self) -> Result<f32, Error> {
        let mut v = [0.0f32];
        self.data.copy_to(v.as_mut_slice())?;
        Ok(v[0])
    }
}

/// The cross-entropy of the softmax of each row of `logits` against its
/// label, summed over the rows, and its gradient with respect to `logits`
/// divided by how many rows there are: `nn::loss::softmax_cross_entropy`,
/// in its order.
export fn softmax_cross_entropy<'g>(
    logits: &Matrix<'g>,
    labels: { l: &Labels<'g> | l.len() == logits.rows() && l.classes() == logits.cols() },
) -> Result<
    (Loss<'g>, { d: Matrix<'g> | d.rows() == logits.rows() && d.cols() == logits.cols() }),
    Error,
> with {alloc, panic} {
    let gpu: &'g Gpu<'g> = logits.gpu();
    let (rows, cols) = (logits.rows(), dim(logits.cols()));
    let mut each: Buffer<'g, f32> = Buffer::zeros(gpu.ctx, rows)?;
    gpu.ce_rows.run(rows, &[each.write(), logits.read(), labels.read(), Arg::of(&cols)])?;
    let mut total: { t: Buffer<'g, f32> | t.len() == 1 } = Buffer::zeros(gpu.ctx, 1)?;
    gpu.total.run(1, &[total.write(), each.read()])?;
    let scale = 1.0f32 / f32::nearest(rows);
    let mut d = Matrix::zeros(gpu, rows, logits.cols())?;
    let n = d.len();
    gpu.ce_grad.run(
        n,
        &[d.write(), logits.read(), labels.read(), Arg::of(&cols), Arg::of(&scale)],
    )?;
    Ok((Loss { data: total }, d))
}

/// Of row `r` of `z`, `cols` wide: `m`, the greatest, the first of those
/// if several are; and `s`, the sum of `exp(z[j] - m)`, in order from 0.
/// `None` past `z`'s end.
fn softmax_of(z: &[f32], r: u32, cols: u32) -> Option<(u64, f32, f32)> with {} {
    let base = r as u64 * cols as u64;
    if cols == 0 || base >= z.len() as u64 || z.len() as u64 - base < cols as u64 {
        return None;
    }
    let row = z.slice(base as usize..base as usize + cols as usize);
    let mut m = row[0];
    for j in 1..row.len() {
        if row[j] > m {
            m = row[j];
        }
    }
    let mut s = 0.0f32;
    for j in 0..row.len() {
        s = s + (row[j] - m).exp();
    }
    Some((base, m, s))
}

/// Row `i`'s loss, `ln(s) - (z[y] - m)`, `y` its label.
#[kernel]
fn ce_rows(i: usize, l: &mut f32, z: &[f32], labels: &[u8], cols: u32) with {} {
    if i >= labels.len() || i > 4294967295 {
        return;
    }
    let y = labels[i] as u64;
    let Some((base, m, s)) = softmax_of(z, i as u32, cols) else {
        return;
    };
    if y >= cols as u64 {
        return;
    }
    let Some(at) = checked_add(base, y) else {
        return;
    };
    if at >= z.len() as u64 {
        return;
    }
    *l = s.ln() - (z[at as usize] - m);
}

/// The sum of `l`, in order from 0.
#[kernel]
fn total(_: usize, out: &mut f32, l: &[f32]) with {} {
    let mut s = 0.0f32;
    for r in 0..l.len() {
        s = s + l[r];
    }
    *out = s;
}

/// Element `i` of the gradient: `(p - [j == y]) * scale`, `p = exp(z[j] -
/// m) / s`.
#[kernel]
fn ce_grad(i: usize, d: &mut f32, z: &[f32], labels: &[u8], cols: u32, scale: f32) with {} {
    let Some((r, j)) = split(i, cols) else {
        return;
    };
    if r as usize >= labels.len() {
        return;
    }
    let y = labels[r as usize] as u32;
    let Some((base, m, s)) = softmax_of(z, r, cols) else {
        return;
    };
    let Some(at) = checked_add(base, j as u64) else {
        return;
    };
    if at >= z.len() as u64 {
        return;
    }
    let p = (z[at as usize] - m).exp() / s;
    *d = if j == y { (p - 1.0) * scale } else { p * scale };
}
