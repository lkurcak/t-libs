//! A pattern's nodes, made an NFA on bytes: instructions, each pointing to
//! those it goes on to by their indices, which the checker proves are
//! instructions.

use alloc::list::List;
use crate::class::{Class, Seq};
use crate::error::Kind;
use crate::parse::{Look, Node, Repeat};

/// An instruction, which goes on to the instructions its `I`s say.
#[derive(Discard, Send where I: Send, Sync where I: Sync)]
pub enum Inst<I> {
    /// A match.
    Match,
    /// A byte from the first to the second, then on.
    Range(u8, u8, I),
    /// A byte in one of the ranges, then on to where that range says. A
    /// byte may be in several, as a class's sequences are each a range of
    /// first bytes, and each goes on to its own.
    Ranges(List<Trans<I>>),
    /// On to both, the first preferred.
    Split(I, I),
    /// On, if the place is where it is.
    Look(Look, I),
}

/// A byte from `lo` to `hi`, then on to `next`.
#[derive(Copy, Discard, Send where I: Send, Sync where I: Sync)]
pub struct Trans<I> { pub lo: u8, pub hi: u8, pub next: I }

/// The most instructions a pattern may compile to.
const LIMIT: usize = 1000000;

/// Instructions, each of which goes on only to instructions: those before
/// it, or, through a `Split` a loop came back to, after it.
#[derive(Discard, Send, Sync)]
pub struct Prog { pub insts: List<Inst<{ t: usize | t < insts.len() }>> }

/// A program, where it starts, and where it starts unanchored: a loop of
/// any byte, the least preferred, before the start, as `(?s-u:.)*?` is.
#[derive(Discard, Send, Sync)]
pub struct Nfa {
    pub prog: Prog,
    pub start: { s: usize | s < prog.insts.len() },
    pub unanchored: { u: usize | u < prog.insts.len() },
}

/// Compiles `node`, to match it forward, or, if `rev`, back from where a
/// match ends to where it starts: the reverse of each concatenation and
/// of each char's UTF-8, and `^` and `$` swapped.
pub fn compile(node: &Node, rev: bool) -> Result<Nfa, Kind> with alloc {
    let mut prog = Prog { insts: List::new() };
    let m = prog.push(Inst::Match);
    let start = prog.node(node, m, rev)?;
    // The loop: a `Split` that prefers the start to a byte, which goes
    // back to it.
    let u = prog.push(Inst::Split(start, start));
    let any = prog.push(Inst::Range(0, 255, u));
    prog.insts.set(u, Inst::Split(start, any));
    if prog.insts.len() > LIMIT {
        return Err(Kind::TooBig);
    }
    Ok(Nfa { prog, start, unanchored: u })
}

impl Prog {
    /// How many instructions it has.
    #[measure]
    pub fn len(&self) -> usize { self.insts.len() }

    /// Adds `inst`, and gives its index.
    fn push(&mut self, inst: Inst<{ t: usize | t < self.len() }>) -> { id: usize | id < self.len() }
    with alloc
    ensures
        self.len() == old(self.len()) + 1,
    {
        let id = self.insts.len();
        self.insts.push(inst);
        id
    }

    /// Compiles `node`, to go on to `k` after it: gives where it starts.
    /// It's compiled back to front, so that whatever an instruction goes
    /// on to is there before it, but for a loop's `Split`, which is put
    /// in first and made what it is once its body is.
    fn node(
        &mut self,
        node: &Node,
        k: { k: usize | k < self.len() },
        rev: bool,
    ) -> Result<{ e: usize | e < self.len() }, Kind>
    with alloc
    ensures
        self.len() >= old(self.len()),
    {
        if self.insts.len() > LIMIT {
            return Err(Kind::TooBig);
        }
        match node {
            Node::Empty => Ok(k),
            Node::Class(c) => Ok(self.class(c, k, rev)),
            Node::Look(l) => {
                let l = match *l {
                    Look::Start if rev => Look::End,
                    Look::End if rev => Look::Start,
                    other => other,
                };
                Ok(self.push(Inst::Look(l, k)))
            },
            Node::Concat(items) => {
                // The last first, or, reversed, the first.
                let mut next = k;
                let mut i = items.len();
                while i > 0 invariant next < self.len() && i <= items.len() {
                    i = i - 1;
                    let j = if rev { items.len() - 1 - i } else { i };
                    next = self.node(&items[j], next, rev)?;
                }
                Ok(next)
            },
            Node::Alt(items) => {
                // The last, then each before it with a `Split` that
                // prefers it to the rest.
                let mut i = items.len();
                if i == 0 {
                    return Ok(k);
                }
                i = i - 1;
                let mut rest = self.node(&items[i], k, rev)?;
                while i > 0 invariant rest < self.len() && k < self.len() && i <= items.len() {
                    i = i - 1;
                    let e = self.node(&items[i], k, rev)?;
                    rest = self.push(Inst::Split(e, rest));
                }
                Ok(rest)
            },
            Node::Repeat(r) => self.repeat(r, k, rev),
        }
    }

    /// `r`, then on to `k`: `min` copies of its node, then either a loop of
    /// it or `max - min` more, each but the first only after another.
    fn repeat(
        &mut self,
        r: &Repeat,
        k: { k: usize | k < self.len() },
        rev: bool,
    ) -> Result<{ e: usize | e < self.len() }, Kind>
    with alloc
    ensures
        self.len() >= old(self.len()),
    {
        let mut next = k;
        let mut copies = r.min;
        match r.max {
            None => {
                // A `Split` to the node or on, which the node goes back
                // to: put in first, to go on to, and made what it is after.
                let s = self.push(Inst::Split(k, k));
                let body = self.node(&*r.node, s, rev)?;
                self.insts.set(s, if r.greedy {
                    Inst::Split(body, k)
                } else {
                    Inst::Split(k, body)
                });
                if copies == 0 && r.node.can_be_empty() {
                    // `x*` is `(x+)?` where `x` can match nothing, as in
                    // Rust's regex (its issue 779): a thread through the
                    // loop's `Split` that came back to it having taken
                    // nothing finds it taken, so the loop's way on, which
                    // follows, would be preferred to what `x` takes. Here
                    // what `x` takes nothing through goes on to the loop's
                    // way on before what it takes something through.
                    next = self.push(if r.greedy {
                        Inst::Split(body, k)
                    } else {
                        Inst::Split(k, body)
                    });
                } else if copies == 0 {
                    next = s;
                } else {
                    // `a+` is `a` and then the loop: its first copy is
                    // the loop's body.
                    next = body;
                    copies = copies - 1;
                }
            },
            Some(max) => {
                let mut extra = if max > r.min { max - r.min } else { 0 };
                while extra > 0 invariant next < self.len() && k < self.len() {
                    let body = self.node(&*r.node, next, rev)?;
                    next = self.push(if r.greedy {
                        Inst::Split(body, k)
                    } else {
                        Inst::Split(k, body)
                    });
                    extra = extra - 1;
                }
            },
        }
        while copies > 0 invariant next < self.len() {
            next = self.node(&*r.node, next, rev)?;
            copies = copies - 1;
        }
        Ok(next)
    }

    /// A char of `c`, then on to `k`: its UTF-8 sequences, each a chain of
    /// `Range`s, after a `Ranges` of their first bytes if there's more than
    /// one; or, if `rev`, each chain from its last byte to its first, after
    /// a `Ranges` of their last bytes.
    fn class(
        &mut self,
        c: &Class,
        k: { k: usize | k < self.len() },
        rev: bool,
    ) -> { e: usize | e < self.len() } with alloc ensures self.len() >= old(self.len()) {
        let seqs = c.sequences();
        if seqs.len() == 1 {
            let s = seqs[0];
            return self.chain(&s, s.len(), k, rev);
        }
        // The `Ranges` first, its transitions put in as their chains are
        // made: a list of them made here first would hold indices into
        // `self`, which a local's refinement can't name.
        let r = self.push(Inst::Ranges(List::new()));
        for s in seqs.iter() invariant r < self.len() && k < self.len() {
            // A sequence is a byte or more, which `class` doesn't know.
            let n = s.len();
            if n == 0 {
                continue;
            }
            // The chain of all but the byte the `Ranges` takes.
            let next = self.chain(s, n - 1, k, rev);
            let (lo, hi) = if rev { s.range(n - 1) } else { s.first() };
            self.add_trans(r, Trans { lo, hi, next });
        }
        r
    }

    /// A chain of `Range`s of `n` of the bytes of `s`, then on to `k`: from
    /// its last `n`, the first to the last, or, if `rev`, from its first
    /// `n`, the last to the first.
    fn chain(
        &mut self,
        s: &Seq,
        n: { n: usize | n <= s.len() },
        k: { k: usize | k < self.len() },
        rev: bool,
    ) -> { e: usize | e < self.len() } with alloc ensures self.len() >= old(self.len()) {
        // Built back to front, so the byte taken last is put in first.
        let mut next = k;
        let mut i: usize = 0;
        while i < n invariant next < self.len() && i <= n {
            let j = if rev { i } else { s.len() - 1 - i };
            let (lo, hi) = s.range(j);
            next = self.push(Inst::Range(lo, hi, next));
            i = i + 1;
        }
        next
    }

    /// Adds `t` to the `Ranges` at `r`.
    fn add_trans(
        &mut self,
        r: { r: usize | r < self.len() },
        t: Trans<{ t: usize | t < self.len() }>,
    ) with alloc ensures self.len() == old(self.len()) {
        if let Inst::Ranges(l) = &mut self.insts[r] {
            l.push(t);
        }
    }
}
