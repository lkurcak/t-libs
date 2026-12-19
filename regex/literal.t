//! Literals every match holds, and the bytes every match starts with,
//! looked for in a haystack before the VM is run, as Rust's `regex` does:
//! the VM takes 20 ns or so a byte, and a literal is found at a tenth of a
//! nanosecond (`memchr`).
//!
//! A needle here is a set of bytes for each place, a byte from each in
//! turn, so the `[aA]` of `(?i)a` is in one, as `a` is. Needles come from
//! the top of the pattern: the chars one after another in it, the whole of
//! `PM_RESUME`, or a run of them, `_RESUME` in `[A-Z]+_RESUME`, or each
//! alternative's first run in an alternation. Where they start every
//! match, a search skips to the next; where a match only holds one, a
//! search with no thread alive stops when there's none ahead. Where the
//! pattern is nothing but them, the needle found first is the match, and
//! the VM isn't run at all.

use alloc::list::List;
use core::num::{checked_add, saturating_add};
use crate::Match;
use crate::class::Class;
use crate::compile::{Inst, Nfa};
use crate::parse::Node;

/// How many of each ASCII byte there are in 10,000 bytes of text, at
/// least 1: of t-lang's tree and Linux's, half each. Every other byte is
/// fewer than 1. A needle is looked for at its rarest place, the one whose
/// bytes add up to least.
const FREQ: [u16; 128] = [
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    132,
    278,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    2224,
    7,
    42,
    27,
    1,
    3,
    23,
    17,
    108,
    108,
    40,
    6,
    148,
    44,
    70,
    59,
    169,
    70,
    54,
    41,
    39,
    25,
    33,
    20,
    30,
    25,
    73,
    60,
    15,
    64,
    37,
    4,
    2,
    95,
    29,
    89,
    59,
    101,
    49,
    30,
    22,
    80,
    1,
    16,
    58,
    51,
    64,
    58,
    61,
    7,
    76,
    96,
    101,
    28,
    21,
    13,
    17,
    10,
    3,
    22,
    6,
    22,
    1,
    386,
    51,
    283,
    65,
    172,
    174,
    497,
    152,
    60,
    105,
    272,
    4,
    34,
    168,
    139,
    297,
    242,
    120,
    10,
    261,
    293,
    368,
    130,
    49,
    49,
    63,
    70,
    8,
    38,
    12,
    38,
    1,
    1,
];

/// What looking for more than three bytes costs besides how often they
/// are: eight looked up at a time take a quarter of a nanosecond a byte,
/// and `memchr`'s a sixteenth, as if a needle were found, and not there, in
/// one byte in twenty, at four nanoseconds each.
const SLOW: u64 = 500;

/// The longest a needle is: a longer run of chars is cut to it.
const LONGEST: usize = 64;

/// The most needles, one for each alternative.
const MOST: usize = 16;

/// Some of the 256 bytes: 1 for each that's one, and 0 for the rest, so
/// that eight can be looked up and put together with `|`, with no branch.
#[derive(Copy, Discard, Send, Sync)]
pub struct Bytes { has: [u8; 256] }

impl Bytes {
    /// None of them.
    pub fn none() -> Bytes with {} { Bytes { has: [0; 256] } }

    /// Whether `b` is one.
    pub fn has(&self, b: u8) -> bool with {} { self.has[b as usize] != 0 }

    /// Adds those from `lo` to `hi`.
    fn add(&mut self, lo: u8, hi: u8) with {} {
        let mut b = lo as usize;
        let top = hi as usize;
        while b <= top {
            self.has[b] = 1;
            b = b + 1;
        }
    }

    /// Adds `other`'s.
    fn union(&mut self, other: &Bytes) with {} {
        let mut b: usize = 0;
        while b < 256 {
            if other.has[b] != 0 {
                self.has[b] = 1;
            }
            b = b + 1;
        }
    }

    /// How many there are.
    fn count(&self) -> usize with {} {
        let mut n: usize = 0;
        let mut b: usize = 0;
        while b < 256 invariant n <= b {
            if self.has[b] != 0 {
                n = n + 1;
            }
            b = b + 1;
        }
        n
    }

    /// What looking for them costs: how often they are, `freq`, and `SLOW`
    /// more if there are more than three, which aren't looked for eight
    /// bytes at a time.
    fn cost(&self) -> u64 with {} {
        let c = self.freq();
        if self.count() > 3 { saturating_add(c, SLOW) } else { c }
    }

    /// How many of them there are in 10,000 bytes of text: their `FREQ`s.
    fn freq(&self) -> u64 with {} {
        let mut c: u64 = 0;
        let mut b: usize = 0;
        while b < 256 {
            if self.has[b] != 0 {
                let f = if b < 128 { FREQ[b] } else { 1 };
                c = saturating_add(c, f as u64);
            }
            b = b + 1;
        }
        c
    }

    /// Where one of them first is in `hay` from `from` on: eight bytes
    /// looked up at a time, which takes 0.27 ns a byte where one at a time
    /// takes 0.47.
    pub fn find(&self, hay: &[u8], from: usize) -> Option<{ i: usize | i >= from && i < hay.len() }>
    with {}
    {
        let t = &self.has;
        let n = hay.len();
        let mut i = from;
        while i <= n && n - i >= 8 invariant i >= from {
            let any = t[hay[i] as usize]
                | t[hay[i + 1] as usize]
                | t[hay[i + 2] as usize]
                | t[hay[i + 3] as usize]
                | t[hay[i + 4] as usize]
                | t[hay[i + 5] as usize]
                | t[hay[i + 6] as usize]
                | t[hay[i + 7] as usize];
            if any != 0 {
                break;
            }
            i = i + 8;
        }
        while i < n invariant i >= from {
            if t[hay[i] as usize] != 0 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }
}

/// How the bytes of a needle's place are looked for: `memchr`'s, eight
/// bytes at a time, for up to three, and eight looked up at a time for
/// more.
#[derive(Copy, Discard, Send, Sync)]
enum Scan { One(u8), Two(u8, u8), Three(u8, u8, u8), Any(Bytes) }

impl Scan {
    /// How `set` is looked for.
    fn of(set: &Bytes) -> Scan with {} {
        let mut few: [u8; 3] = [0; 3];
        let mut n: usize = 0;
        let mut b: usize = 0;
        while b < 256 invariant n <= 3 {
            if set.has[b] != 0 {
                if n == 3 {
                    return Scan::Any(*set);
                }
                few[n] = b as u8;
                n = n + 1;
            }
            b = b + 1;
        }
        if n == 1 {
            Scan::One(few[0])
        } else if n == 2 {
            Scan::Two(few[0], few[1])
        } else if n == 3 {
            Scan::Three(few[0], few[1], few[2])
        } else {
            Scan::Any(*set)
        }
    }

    /// Where one of its bytes first is in `hay` from `from` on.
    fn find(&self, hay: &[u8], from: usize) -> Option<{ i: usize | i >= from && i < hay.len() }>
    with {}
    {
        match self {
            Scan::One(a) => memchr::find(hay, from, *a),
            Scan::Two(a, b) => memchr::find2(hay, from, *a, *b),
            Scan::Three(a, b, c) => memchr::find3(hay, from, *a, *b, *c),
            Scan::Any(set) => set.find(hay, from),
        }
    }
}

/// Needles, each the bytes of a place in turn, one of which every match
/// holds, or starts with.
#[derive(Discard, Send, Sync)]
pub struct Literals {
    /// In the order the pattern prefers them, each longer than `anchor`.
    needles: List<List<Bytes>>,
    /// The place in each that's looked for.
    anchor: usize,
    /// How its bytes, of every needle, are looked for.
    scan: Scan,
    /// The next rarest place, and its bytes, of every needle: looked at
    /// before each needle is, as the bytes looked for are often there.
    second: Option<(usize, Bytes)>,
    /// Whether every match starts with a needle, not only holds one.
    pub prefix: bool,
    /// Whether the pattern is the needles and nothing else, so that a
    /// needle is a match, and the first found, of the first needle there,
    /// the one a search finds.
    pub exact: bool,
}

impl Literals {
    /// The first needle in `hay` that starts at `from` or after, and of
    /// those that start there, the first in the pattern's order: where it
    /// is.
    pub fn find(
        &self,
        hay: &[u8],
        from: usize,
    ) -> Option<{ m: Match | m.start >= from && m.end <= hay.len() }> with {} {
        let k = self.anchor;
        let Some(start) = checked_add(from, k) else { return None };
        let mut i = start;
        while let Some(hit) = self.scan.find(hay, i) invariant i >= k && i - k >= from {
            let s = hit - k;
            if let Some((k2, set)) = &self.second {
                let there = match hay.get(saturating_add(s, *k2)) {
                    Some(b) => set.has(*b),
                    None => false,
                };
                if !there {
                    i = hit + 1;
                    continue;
                }
            }
            for n in self.needles.iter() {
                if let Some(end) = holds(hay, s, n) {
                    return Some(Match { start: s, end });
                }
            }
            i = hit + 1;
        }
        None
    }
}

/// Where `needle` ends, if it's in `hay` from `s`.
fn holds(
    hay: &[u8],
    s: usize,
    needle: &List<Bytes>,
) -> Option<{ e: usize | e >= s && e <= hay.len() }> with {} {
    let n = needle.len();
    if s > hay.len() || hay.len() - s < n {
        return None;
    }
    let mut j: usize = 0;
    while j < n {
        if !needle[j].has(hay[s + j]) {
            return None;
        }
        j = j + 1;
    }
    Some(s + n)
}

/// A part of a concatenation, as needles see it.
#[derive(Discard)]
enum Piece {
    /// A char whose UTF-8 is a byte from each set in turn, of a class
    /// whose chars' UTF-8 are all as long: and whether each byte string
    /// those take is the UTF-8 of one of its chars, not only some.
    Chars(List<Bytes>, bool),
    /// Nothing taken: and whether it always holds, as the empty string
    /// does, where `^` and `\b` only hold at some places.
    Nothing(bool),
    /// Anything else, as a repeat or an alternation, or a class with chars
    /// of more than one length.
    Other,
}

/// The parts of `node`, a concatenation's inside one too, onto `out`.
fn pieces(node: &Node, out: &mut List<Piece>) with alloc {
    match node {
        Node::Concat(items) => {
            for n in items.iter() {
                pieces(n, out);
            }
        },
        Node::Empty => out.push(Piece::Nothing(true)),
        Node::Look(_) => out.push(Piece::Nothing(false)),
        Node::Class(c) => out.push(chars(c)),
        Node::Alt(_) | Node::Repeat(_) => out.push(Piece::Other),
    }
}

/// A char of `c`, as needles see it.
fn chars(c: &Class) -> Piece with alloc {
    let seqs = c.sequences();
    let Some(first) = seqs.first() else { return Piece::Other };
    let len = first.len();
    let mut sets: List<Bytes> = List::filled(len, Bytes::none());
    for s in seqs.iter() invariant sets.len() == len {
        if s.len() != len {
            return Piece::Other;
        }
        let mut i: usize = 0;
        while i < len invariant sets.len() == len {
            let (lo, hi) = s.range(i);
            sets[i].add(lo, hi);
            i = i + 1;
        }
    }
    Piece::Chars(sets, seqs.len() == 1 || len == 1)
}

/// Runs of chars one after another in a concatenation's parts.
#[derive(Discard)]
struct Runs {
    /// Each run's sets, and whether it starts the concatenation, with
    /// only what takes nothing before it.
    runs: List<(List<Bytes>, bool)>,
    /// Whether the parts are one run and what always holds: then a match
    /// is the run's bytes, and every place they are is one.
    whole: bool,
}

/// The runs of `node`'s parts.
fn runs(node: &Node) -> Runs with alloc {
    let mut parts: List<Piece> = List::new();
    pieces(node, &mut parts);
    let mut runs: List<(List<Bytes>, bool)> = List::new();
    let mut run: List<Bytes> = List::new();
    let mut run_starts = true;
    let mut first = true;
    let mut whole = true;
    for p in parts.iter() {
        match p {
            Piece::Chars(sets, exact) => {
                if run.is_empty() {
                    run_starts = first;
                }
                for s in sets.iter() {
                    if run.len() < LONGEST {
                        run.push(*s);
                    } else {
                        whole = false;
                    }
                }
                if !*exact {
                    whole = false;
                }
            },
            Piece::Nothing(always) => {
                if !*always {
                    whole = false;
                }
            },
            Piece::Other => {
                whole = false;
                first = false;
                if !run.is_empty() {
                    runs.push((run, run_starts));
                    run = List::new();
                }
            },
        }
    }
    if !run.is_empty() {
        runs.push((run, run_starts));
    }
    Runs { whole: whole && runs.len() == 1, runs }
}

/// The place in each of `needles` that's best looked for, the rarest, of
/// those all of them have: it, its bytes, of every needle, and what they
/// cost.
fn anchor(
    needles: &List<List<Bytes>>,
    not: Option<usize>,
    scanned: bool,
) -> Option<(usize, Bytes, u64)> with {} {
    let mut least = LONGEST;
    for n in needles.iter() {
        if n.len() < least {
            least = n.len();
        }
    }
    let mut best: Option<(usize, Bytes, u64)> = None;
    let mut k: usize = 0;
    while k < least {
        if not == Some(k) {
            k = k + 1;
            continue;
        }
        let mut set = Bytes::none();
        for n in needles.iter() {
            if let Some(s) = n.get(k) {
                set.union(s);
            }
        }
        let cost = if scanned { set.cost() } else { set.freq() };
        let better = match &best {
            Some((_, _, c)) => cost < *c,
            None => true,
        };
        if better {
            best = Some((k, set, cost));
        }
        k = k + 1;
    }
    best
}

/// Literals for `needles`, which every match starts with if `prefix`, and
/// which are the pattern if `exact`.
fn literals_of(needles: List<List<Bytes>>, prefix: bool, exact: bool) -> Option<Literals> with {} {
    if needles.is_empty() || needles.len() > MOST {
        return None;
    }
    let (k, set, _) = anchor(&needles, None, true)?;
    let second = match anchor(&needles, Some(k), false) {
        Some((k2, set2, _)) => Some((k2, set2)),
        None => None,
    };
    Some(Literals { needles, anchor: k, scan: Scan::of(&set), second, prefix, exact })
}

/// The needles of `node`, if it has any: of an alternation, each
/// alternative's first run, if each starts with one; otherwise the run
/// that starts the pattern, if it has one that's not much more often in
/// text than the rarest of its other runs, or that one.
pub fn literals(node: &Node) -> Option<Literals> with alloc {
    if let Node::Alt(items) = node {
        let mut needles: List<List<Bytes>> = List::new();
        let mut exact = true;
        for item in items.iter() {
            let r = runs(item);
            exact = exact && r.whole;
            let mut runs = r.runs;
            if runs.is_empty() {
                return None;
            }
            let (run, starts) = runs.remove(0);
            if !starts {
                return None;
            }
            needles.push(run);
        }
        return literals_of(needles, true, exact);
    }
    let r = runs(node);
    let whole = r.whole;
    let mut runs = r.runs;
    // The rarest run, and how rare the one that starts the pattern is, if
    // one does: only the first can.
    let mut rarest: Option<(usize, u64)> = None;
    let mut start: Option<u64> = None;
    let mut i: usize = 0;
    while i < runs.len() {
        let (run, starts) = &runs[i];
        let cost = rarity(run);
        if *starts {
            start = Some(cost);
        }
        let better = match rarest {
            Some((_, c)) => cost < c,
            None => true,
        };
        if better {
            rarest = Some((i, cost));
        }
        i = i + 1;
    }
    let (i, cost) = rarest?;
    // A run that starts every match lets a search skip to it, which is
    // worth its being found a few times as often.
    let (i, prefix, exact) = match start {
        Some(c) if c / 4 <= cost => (0, true, whole),
        _ => (i, false, false),
    };
    if i >= runs.len() {
        return None;
    }
    let (run, _) = runs.remove(i);
    let mut needles: List<List<Bytes>> = List::new();
    needles.push(run);
    literals_of(needles, prefix, exact)
}

/// How often the rarest place of `run` is in 10,000 bytes of text.
fn rarity(run: &List<Bytes>) -> u64 with {} {
    let mut least: u64 = 18_446_744_073_709_551_615;
    for s in run.iter() {
        let c = s.cost();
        if c < least {
            least = c;
        }
    }
    least
}

/// The bytes a match can start with, if it can't be empty and they aren't
/// all 256: each that a thread from the start takes first, through every
/// `Split` and `Look`.
pub fn first_bytes(nfa: &Nfa) -> Option<Bytes> with alloc {
    let insts = &nfa.prog.insts;
    let mut seen: List<bool> = List::filled(insts.len(), false);
    let mut todo: List<usize> = List::new();
    let mut set = Bytes::none();
    todo.push(nfa.start);
    while let Some(pc) = todo.pop() invariant seen.len() == insts.len() {
        if pc >= seen.len() || seen[pc] {
            continue;
        }
        seen.set(pc, true);
        match &insts[pc] {
            Inst::Match => return None,
            Inst::Range(lo, hi, _) => set.add(*lo, *hi),
            Inst::Ranges(ts) => {
                for t in ts.iter() {
                    set.add(t.lo, t.hi);
                }
            },
            Inst::Split(x, y) => {
                todo.push(*y);
                todo.push(*x);
            },
            Inst::Look(_, x) => todo.push(*x),
        }
    }
    if set.count() == 256 { None } else { Some(set) }
}
