//! The Pike VM: every thread of the NFA run at once, a byte at a time, so a
//! search takes time linear in the haystack, the program's length times
//! the haystack's at most.
//!
//! The threads at a place are in the order they're preferred, as a
//! backtracking search would try them, so the first match found is the
//! one Perl's and Rust's regexes find, the leftmost and, of those, the one
//! the pattern prefers. A thread that reaches the match drops every thread
//! after it; those before it may go on to a match they prefer, which
//! replaces it.

use alloc::list::List;
use core::mem::{replace, swap};
use crate::{Match, Regex};
use crate::dfa;
use crate::dfa::Dfa;
use crate::compile::{Inst, Prog};
use crate::parse::Look;

/// A thread: the instruction it's at, and where its match started.
#[derive(Copy, Discard, Send, Sync)]
struct Thread<P, S> { pc: P, start: S }

/// The threads at the place `at`: each instruction at most once, in the
/// order they're preferred. `items` has every instruction `on` says, those
/// that take no byte too, so that clearing it clears `on`.
#[derive(Discard)]
struct Threads {
    at: usize,
    on: List<bool>,
    items: List<Thread<{ p: usize | p < on.len() }, { s: usize | s <= at }>>,
    stack: List<Thread<{ p: usize | p < on.len() }, { s: usize | s <= at }>>,
}

/// What a place is next to, for `^`, `$`, `\b` and `\B`.
#[derive(Copy, Discard)]
struct Here { start: bool, end: bool, word_before: bool, word_after: bool }

/// What a search needs besides the regex and the haystack, kept from one
/// search to the next: the lazy DFAs of the last regex searched for, one
/// to find where a match ends and one, of the pattern reversed, where it
/// starts, and the VM's lists, emptied, to keep their buffers.
#[derive(Discard, Send, Sync)]
export struct Cache {
    a: List<bool>,
    b: List<bool>,
    items_a: List<Thread<usize, usize>>,
    stack_a: List<Thread<usize, usize>>,
    items_b: List<Thread<usize, usize>>,
    stack_b: List<Thread<usize, usize>>,
    pub fwd: Dfa,
    pub rev: Dfa,
    /// The words each DFA's states may take before they're cleared.
    pub full: { f: usize | f <= dfa::MOST },
}

impl Cache {
    /// A cache for any regex. It keeps the states of the last one it
    /// searched for, which it knows by a fingerprint of its pattern, 64
    /// bits: searching for another, it starts again. Each of its two DFAs
    /// takes up to 4 MB, and is cleared when it would take more.
    export fn new() -> Cache { Cache::with_capacity(4194304) }

    /// A cache whose DFAs each take up to about `bytes`, up to 2 GB: fewer
    /// states are kept, and a search that needs more than fit clears them
    /// and goes on, or, if it clears them too often, has the VM search.
    export fn with_capacity(bytes: usize) -> Cache {
        let words = bytes / 8;
        Cache {
            a: List::new(),
            b: List::new(),
            items_a: List::new(),
            stack_a: List::new(),
            items_b: List::new(),
            stack_b: List::new(),
            fwd: Dfa::none(),
            rev: Dfa::none(),
            full: if words > dfa::MOST { dfa::MOST } else { words },
        }
    }

    /// `re.is_match(hay)`, by the lazy DFA this cache keeps, which is made
    /// as the search goes, and the VM if it gives up.
    export fn is_match(&mut self, re: &Regex, hay: &[u8]) -> bool with alloc {
        dfa::is_match(re, self, hay)
    }

    /// `re.find_at(hay, at)`, by the lazy DFAs this cache keeps, which are
    /// made as the search goes, and the VM if they give up.
    export fn find_at(
        &mut self,
        re: &Regex,
        hay: &[u8],
        at: { a: usize | a <= hay.len() },
    ) -> Option<{ m: Match | m.end <= hay.len() }> with alloc { dfa::find(re, self, hay, at) }
}

impl Threads {
    /// How many instructions there are.
    #[measure]
    fn size(&self) -> usize { self.on.len() }

    /// Empties it, to be the threads at `at`.
    fn clear(&mut self, at: usize) with {} ensures self.size() == old(self.size()), self.at == at {
        for t in self.items.iter() {
            self.on.set(t.pc, false);
        }
        self.items.clear();
        self.stack.clear();
        self.at = at;
    }

    /// Adds a thread at `pc` that started at `start`, and every thread it
    /// leads to without taking a byte, in the order they're preferred.
    fn add(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        pc: { p: usize | p < self.size() },
        start: { s: usize | s <= self.at },
        here: Here,
    ) with alloc ensures self.size() == old(self.size()), self.at == old(self.at) {
        self.stack.push(Thread { pc, start });
        while let Some(t) = self.stack.pop() invariant self.size() == old(self.size())
            && self.at == old(self.at)
            && prog.insts.len() == self.size()
        {
            if self.on[t.pc] {
                continue;
            }
            self.on.set(t.pc, true);
            self.items.push(t);
            match &prog.insts[t.pc] {
                Inst::Split(x, y) => {
                    // `y` second, so `x`, and all it leads to, comes first.
                    self.stack.push(Thread { pc: *y, start: t.start });
                    self.stack.push(Thread { pc: *x, start: t.start });
                },
                Inst::Look(l, x) => {
                    if holds(*l, here) {
                        self.stack.push(Thread { pc: *x, start: t.start });
                    }
                },
                Inst::Match | Inst::Range(_, _, _) | Inst::Ranges(_) => {},
            }
        }
    }
}

/// Whether the place `here` is where `l` says.
fn holds(l: Look, here: Here) -> bool with {} {
    match l {
        Look::Start => here.start,
        Look::End => here.end,
        Look::Word => here.word_before != here.word_after,
        Look::NotWord => here.word_before == here.word_after,
    }
}

/// What the place `at` of `hay` is next to.
fn here(hay: &[u8], at: { a: usize | a <= hay.len() }) -> Here with {} {
    Here {
        start: at == 0,
        end: at == hay.len(),
        word_before: at > 0 && is_word(hay[at - 1]),
        word_after: at < hay.len() && is_word(hay[at]),
    }
}

/// Whether `b` is a byte of words, `\w`'s: ASCII's letters and digits,
/// and `_`.
fn is_word(b: u8) -> bool with {} {
    (b >= b'0' && b <= b'9') || (b >= b'A' && b <= b'Z') || b == b'_' || (b >= b'a' && b <= b'z')
}

/// Where a match of `re` in `hay` from `pos` on can start, the first
/// such place, when no thread is alive: at the next needle, if every match
/// starts with one; at the next byte a match can start with; or `None` if
/// there's none, or if no needle a match must hold is ahead. `needle` is
/// where one was last found, so that it's looked for again only once the
/// search is past it.
pub fn next_start(
    re: &Regex,
    hay: &[u8],
    pos: { p: usize | p <= hay.len() },
    needle: &mut Option<usize>,
) -> Option<{ p: usize | p >= pos && p <= hay.len() }> with {} {
    if let Some(l) = &re.lits {
        if l.prefix {
            return match l.find(hay, pos) {
                Some(m) => Some(m.start),
                None => None,
            };
        }
        let behind = match *needle {
            Some(q) => q < pos,
            None => true,
        };
        if behind {
            match l.find(hay, pos) {
                Some(m) => *needle = Some(m.start),
                None => return None,
            }
        }
    }
    if let Some(f) = &re.first {
        return match f.find(hay, pos) {
            Some(i) => Some(i),
            None => None,
        };
    }
    Some(pos)
}

/// The first match of `re` in `hay` that starts at `at` or after, the
/// leftmost and the one the pattern prefers; or, if `earliest`, the
/// first found, which ends first, and may not be that one.
pub fn search(
    re: &Regex,
    cache: &mut Cache,
    hay: &[u8],
    at: { a: usize | a <= hay.len() },
    earliest: bool,
) -> Option<{ m: Match | m.end <= hay.len() }> with alloc {
    if let Some(l) = &re.lits {
        if l.exact {
            // The pattern is the needles: the first found is the match,
            // and the first that matches, so the earliest too.
            return match l.find(hay, at) {
                Some(m) => Some(m),
                None => None,
            };
        }
    }
    let nfa = &re.nfa;
    let prog = &nfa.prog;
    let n = prog.insts.len();
    // The cache's lists, all `false`, if they're as long as this needs.
    let a = replace(&mut cache.a, List::new());
    let b = replace(&mut cache.b, List::new());
    let a = if a.len() == n { a } else { List::filled(n, false) };
    let b = if b.len() == n { b } else { List::filled(n, false) };
    // And its lists of threads, emptied: none is of a place or an
    // instruction it isn't.
    let mut items_a = replace(&mut cache.items_a, List::new());
    let mut stack_a = replace(&mut cache.stack_a, List::new());
    let mut items_b = replace(&mut cache.items_b, List::new());
    let mut stack_b = replace(&mut cache.stack_b, List::new());
    items_a.clear();
    stack_a.clear();
    items_b.clear();
    stack_b.clear();
    let mut cur = Threads { at, on: a, items: items_a, stack: stack_a };
    let mut next = Threads { at, on: b, items: items_b, stack: stack_b };
    let mut found: Option<{ m: Match | m.end <= hay.len() }> = None;
    let mut pos = at;
    let mut needle: Option<usize> = None;
    loop invariant cur.size() == n
        && next.size() == n
        && cur.at == pos
        && next.at <= pos
        && pos <= hay.len()
        && n == prog.insts.len()
    {
        if found.is_none() && cur.items.is_empty() {
            // No thread is alive, so a match starts no sooner than where
            // one can: a thread started before it would die without one.
            let Some(p) = next_start(re, hay, pos, &mut needle) else { break };
            cur.clear(p);
            pos = p;
        }
        if found.is_none() {
            // A new thread, the least preferred, as it starts last.
            cur.add(prog, nfa.start, pos, here(hay, pos));
        } else if cur.items.is_empty() {
            break;
        }
        if pos == hay.len() {
            for t in cur.items.iter() {
                if let Inst::Match = &prog.insts[t.pc] {
                    found = Some(Match { start: t.start, end: pos });
                    break;
                }
            }
            break;
        }
        let byte = hay[pos];
        next.clear(pos + 1);
        let there = here(hay, pos + 1);
        for t in cur.items.iter() {
            match &prog.insts[t.pc] {
                Inst::Match => {
                    found = Some(Match { start: t.start, end: pos });
                    break;
                },
                Inst::Range(lo, hi, x) => {
                    if *lo <= byte && byte <= *hi {
                        next.add(prog, *x, t.start, there);
                    }
                },
                Inst::Ranges(ts) => {
                    for r in ts.iter() {
                        if r.lo <= byte && byte <= r.hi {
                            next.add(prog, r.next, t.start, there);
                        }
                    }
                },
                Inst::Split(_, _) | Inst::Look(_, _) => {},
            }
        }
        if earliest && found.is_some() {
            break;
        }
        swap(&mut cur, &mut next);
        pos = pos + 1;
    }
    // Back to the cache, all `false` again, with the lists.
    cur.clear(0);
    next.clear(0);
    let Threads { at: _, on: a, items: items_a, stack: stack_a } = cur;
    let Threads { at: _, on: b, items: items_b, stack: stack_b } = next;
    cache.a = a;
    cache.b = b;
    cache.items_a = items_a;
    cache.stack_a = stack_a;
    cache.items_b = items_b;
    cache.stack_b = stack_b;
    found
}
