//! Optimizers: what to do with the gradients `backward` adds up, beyond
//! `Layer::step`'s plain step down them.

use alloc::list::List;
use core::num::Float;

use crate::Layer;

/// Adam (Kingma and Ba, 2014): each weight's step is its gradient's
/// running mean over the root of its square's, so a weight whose gradient
/// is small, or noisy, still moves about `rate` a step. It keeps those
/// means between steps, a pair for each weight.
///
/// At step `t`, from 1, for each weight `w` with gradient `g`, in `save`'s
/// order: `m = beta1 * m + (1 - beta1) * g`, `v = beta2 * v + (1 - beta2) *
/// (g * g)`, then `w = w - (rate / (1 - beta1^t)) * m / (sqrt(v) /
/// sqrt(1 - beta2^t) + eps)`, each operation rounded in turn. `beta1^t` is
/// the previous step's times `beta1`, rounded, and so is `beta2^t`.
#[derive(Discard where F: Discard)]
export struct Adam<F> {
    rate: F,
    beta1: F,
    beta2: F,
    eps: F,
    /// `beta1` and `beta2` to the power of the steps taken.
    power1: F,
    power2: F,
    /// The running means of each weight's gradient, and of its square.
    m: List<F>,
    v: List<F>,
    /// The weights and their gradients, kept so a step needn't allocate.
    w: List<F>,
    g: List<F>,
}

impl<F: Float> Adam<F> {
    /// Adam with steps of about `rate`, and otherwise PyTorch's defaults:
    /// `beta1` 0.9, `beta2` 0.999, `eps` 10^-8.
    export fn new(rate: F) -> Adam<F> { Adam::tuned(rate, 0.9, 0.999, F::nearest_f64(1e-8)) }

    /// Adam with steps of about `rate`, running means that keep `beta1`
    /// and `beta2` of what they were each step, and `eps` added to each
    /// root so it's never 0.
    export fn tuned(rate: F, beta1: F, beta2: F, eps: F) -> Adam<F> {
        Adam {
            rate,
            beta1,
            beta2,
            eps,
            power1: 1.0,
            power2: 1.0,
            m: List::new(),
            v: List::new(),
            w: List::new(),
            g: List::new(),
        }
    }

    /// About how big its steps are.
    export fn rate(&self) -> F { self.rate }

    /// Makes its steps about `rate`, as a schedule that lowers it does.
    export fn set_rate(&mut self, rate: F) {
        self.rate = rate;
    }

    /// Takes a step of `net`'s weights, from the gradients they've added
    /// up, and makes each gradient 0 again. A net of another size than the
    /// last step's starts the means again from 0.
    export fn step<L: Layer<Num = F>>(&mut self, net: &mut L)
    with alloc
    ensures
        net.inputs() == old(net.inputs())
            && net.outputs() == old(net.outputs())
            && net.parameters() == old(net.parameters()),
    {
        self.w.clear();
        net.save(&mut self.w);
        self.g.clear();
        net.take_gradients(&mut self.g);
        let n = self.w.len();
        if self.m.len() != n || self.v.len() != n {
            self.m = List::filled(n, 0.0);
            self.v = List::filled(n, 0.0);
            self.power1 = 1.0;
            self.power2 = 1.0;
        }
        self.power1 = self.power1 * self.beta1;
        self.power2 = self.power2 * self.beta2;
        let size = self.rate / (1.0 - self.power1);
        let root = (1.0 - self.power2).sqrt();
        let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);
        let (c1, c2) = (1.0 - b1, 1.0 - b2);
        let w = self.w.as_mut_slice();
        let g = self.g.as_slice();
        let m = self.m.as_mut_slice();
        let v = self.v.as_mut_slice();
        for i in 0..n {
            m[i] = b1 * m[i] + c1 * g[i];
            v[i] = b2 * v[i] + c2 * (g[i] * g[i]);
            w[i] = w[i] - size * m[i] / (v[i].sqrt() / root + eps);
        }
        net.load(self.w.as_slice());
    }
}
