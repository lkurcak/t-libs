//! Losses: what a network's outputs cost, and their gradient.

use core::num::Float;
use matrix::Matrix;

/// The cross-entropy of the softmax of each row of `logits` against its
/// label, a column, summed over the rows; and its gradient with respect
/// to `logits`, divided by how many rows there are, so a step follows the
/// mean. Panics if a label isn't a column.
///
/// Row by row, in this order: `m`, the greatest of the row's logits `z`,
/// the first of them if several are; `e[j] = exp(z[j] - m)`; `s`, their
/// sum, in order from 0; the loss, `ln(s) - (z[y] - m)`, where `y` is the
/// label; and the gradient, `(e[j] / s - [j == y]) * (1 / rows)`.
export fn softmax_cross_entropy<F: Float>(
    logits: &Matrix<F>,
    labels: { l: &[u8] | l.len() == logits.rows() },
) -> (F, { d: Matrix<F> | d.rows() == logits.rows() && d.cols() == logits.cols() })
with {alloc, panic}
{
    let mut d = Matrix::zeros(logits.rows(), logits.cols());
    let scale = 1.0 / F::nearest(logits.rows());
    let mut loss = 0.0;
    for i in 0..logits.rows() {
        let z = logits.row(i);
        let y = labels[i] as usize;
        if y >= z.len() {
            panic("a label that isn't one of the outputs");
        }
        let mut m = z[0];
        for j in 1..z.len() {
            if z[j] > m {
                m = z[j];
            }
        }
        let g = d.row_mut(i);
        let mut s = 0.0;
        for j in 0..z.len() {
            let e = (z[j] - m).exp();
            g[j] = e;
            s = s + e;
        }
        loss = loss + (s.ln() - (z[y] - m));
        for j in 0..g.len() {
            let p = g[j] / s;
            g[j] = if j == y { (p - 1.0) * scale } else { p * scale };
        }
    }
    (loss, d)
}
