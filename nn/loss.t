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

/// What a policy gradient step minimizes, as an actor-critic's actor
/// learns: the mean over the rows of `-a ln p(c) - e H(p)`, where `p` is
/// the softmax of the row's logits, `c` its action, a column, `a` its
/// advantage, and `H(p)` the entropy of `p`, `-Σ p ln p`, which `e` asks
/// to keep up, so the policy doesn't settle too soon. Gives the sum over
/// the rows, and the gradient of the mean with respect to `logits`. Panics
/// if an action isn't a column, or its logit is minus infinity.
///
/// A logit of minus infinity is an action that can't be taken: its
/// probability is 0, its part of the entropy 0, and its gradient 0.
///
/// Row by row, in this order: `m`, `e[j]` and `s` as in
/// `softmax_cross_entropy`; `p[j] = e[j] / s`; `l[j] = (z[j] - m) - ln(s)`,
/// `ln p[j]`; `h`, the sum of `p[j] * l[j]` for each `p[j]` more than 0,
/// in order from 0, negated; the loss, `-(a * l[c]) - e * h`; and the
/// gradient, `(a * (p[j] - [j == c]) + e * (p[j] * (l[j] + h))) * (1 /
/// rows)`, or 0 where `p[j]` is 0.
export fn policy_gradient<F: Float>(
    logits: &Matrix<F>,
    actions: { c: &[u8] | c.len() == logits.rows() },
    advantages: { a: &[F] | a.len() == logits.rows() },
    entropy: F,
) -> (F, { d: Matrix<F> | d.rows() == logits.rows() && d.cols() == logits.cols() })
with {alloc, panic}
{
    let mut d = Matrix::zeros(logits.rows(), logits.cols());
    let scale = 1.0 / F::nearest(logits.rows());
    let mut loss = 0.0;
    for i in 0..logits.rows() {
        let z = logits.row(i);
        let c = actions[i] as usize;
        if c >= z.len() {
            panic("an action that isn't one of the outputs");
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
        let ln_s = s.ln();
        let mut h = 0.0;
        for j in 0..z.len() {
            let p = g[j] / s;
            if p > 0.0 {
                h = h + p * (z[j] - m - ln_s);
            }
        }
        h = -h;
        let a = advantages[i];
        let lc = z[c] - m - ln_s;
        if !(g[c] > 0.0) {
            panic("an action that can't be taken");
        }
        loss = loss + (-(a * lc) - entropy * h);
        for j in 0..g.len() {
            let p = g[j] / s;
            g[j] = if p > 0.0 {
                let l = z[j] - m - ln_s;
                let pg = if j == c { p - 1.0 } else { p };
                (a * pg + entropy * (p * (l + h))) * scale
            } else {
                0.0
            };
        }
    }
    (loss, d)
}

/// Half the squared difference of each output from its target, summed;
/// and its gradient with respect to `outputs` divided by how many rows
/// there are, so a step follows the mean over them: `(y - t) * (1 /
/// rows)`.
export fn squared_error<F: Float>(
    outputs: &Matrix<F>,
    targets: { t: &Matrix<F> | t.rows() == outputs.rows() && t.cols() == outputs.cols() },
) -> (F, { d: Matrix<F> | d.rows() == outputs.rows() && d.cols() == outputs.cols() })
with {alloc, panic}
{
    let mut d = Matrix::zeros(outputs.rows(), outputs.cols());
    let scale = 1.0 / F::nearest(outputs.rows());
    let (y, t) = (outputs.as_slice(), targets.as_slice());
    let g = d.as_mut_slice();
    let mut loss = 0.0;
    for i in 0..g.len() {
        let r = y[i] - t[i];
        loss = loss + 0.5 * (r * r);
        g[i] = r * scale;
    }
    (loss, d)
}
