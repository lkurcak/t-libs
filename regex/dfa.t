//! A lazy DFA: the threads of the NFA at a place, as a set of its
//! instructions, made a state the first time a search reaches it, with a
//! row of next states, one for each class of bytes and one for the end,
//! each found the first time it's taken. A search then takes a byte at the
//! cost of looking up the next state, where the VM steps every thread.
//!
//! A state is the instructions of the threads at a place, in the order
//! they're preferred, those that take a byte, the `Match`es, and the
//! `Look`s that can't be told yet, as `$` and `\b` can't until the byte
//! after the place is known; and what's known of the place from what's
//! before it: whether it's the start, and whether the byte before it is a
//! word byte. A match is seen a byte late, in the state after the place it
//! ends at: a match state is one whose state before had a `Match`. As in
//! Rust's `regex-automata`, whose `hybrid` this is.
//!
//! Bytes that no instruction tells apart are a class, whose next states
//! are all the same, so a row has a column for each class: the pattern of
//! `[A-Za-z0-9_]{5}\s+` has eight, and its rows are small enough that the
//! table stays in the fastest cache.
//!
//! A state's id is where its row starts in the table, and each next state
//! in it is refined by the table's length, so a search's every step, the
//! table indexed by the state and the byte's class, is proved. A next
//! state at least `TAG` is one to look at: one not found yet, the dead
//! state, or a match state, `TAG` more than its id.
//!
//! The table is cleared when its states take 4 MB, or what the `Cache`
//! says, and the search goes on from the state it's at; cleared a third
//! time, with fewer than ten bytes searched for each state made since the
//! last, it gives up, and the VM searches for that regex from then on.

use alloc::list::List;
use alloc::map::Map;
use core::mem::{replace, swap};
use core::num::saturating_add;
use crate::{Match, Regex};
use crate::compile::{Inst, Prog};
use crate::vm;
use crate::vm::{Cache, next_start};
use crate::parse::Look;

/// The end, as a byte: the column after every class's.
const END: usize = 256;

/// A next state at least this is to be looked at: a match state, `TAG`
/// more than its id, the dead state, or one not found yet.
const TAG: usize = 1073741824;

/// A next state not found yet.
const UNKNOWN: usize = 2147483648;

/// The dead state, whose row is the first, tagged: no thread is left, and
/// no match ends where it is. The second row is `MATCHED`'s, the state
/// after a match with no thread left.
const DEAD: usize = 1073741824;

/// How many words of 8 bytes the states may take, their rows, their
/// instructions and their keys, before the table is cleared: 4 MB, unless
/// a `Cache` says otherwise.
pub const FULL: usize = 524288;

/// The most words a `Cache` may let them take, 2 GB, so that a state's id
/// is always less than `TAG`.
pub const MOST: usize = 268435456;

/// How many times the table may be cleared before it can give up.
const CLEARS: u32 = 3;

/// How many bytes, for each state made, a search must go through for the
/// table not to give up when it's cleared.
const BYTES_PER_STATE: u64 = 10;

/// A state's flags: the state before it had a `Match`.
const MATCH: u8 = 1;

/// The place is the start of the haystack, or, reversed, its end.
const START: u8 = 2;

/// The byte before the place, or after it, reversed, is a word byte.
const WORD: u8 = 4;

/// A state: its instructions, in the order they're preferred, and its
/// flags.
#[derive(Discard, Send where P: Send, Sync where P: Sync)]
struct State<P> { pcs: List<P>, flags: u8 }

/// What's known of a place, for a `Look`: whether it's the start, and
/// whether the byte before it is a word byte; and, once the byte after it
/// is known, whether it's the end and whether that byte is a word byte.
#[derive(Copy, Discard)]
struct Have { start: bool, word_before: bool, after: Option<After> }

/// What the byte after a place says of it.
#[derive(Copy, Discard)]
struct After { end: bool, word: bool }

/// The DFA gave up: the VM is to search.
#[derive(Copy, Discard)]
pub struct GaveUp {}

/// A lazy DFA for one program, as a search finds its states.
#[derive(Discard, Send, Sync)]
pub struct Dfa {
    /// The fingerprint of the regex it's for.
    id: u64,
    /// Whether a `Match` ends the threads after it, for the leftmost-first
    /// match, or not, for every match, as the reverse search wants.
    first: bool,
    /// Whether the program has a `^` (or, reversed, a `$`), and whether it
    /// has a `\b` or `\B`: a state says what's known of its place only if
    /// it does.
    starts: bool,
    words: bool,
    /// How long a row is: a column for each class, then the end's.
    stride: { n: usize | n >= 1 && n <= 257 },
    /// Each byte's class.
    class: [{ c: usize | c < stride }; 256],
    /// A byte of each class, and `END` for the end's column.
    rep: [usize; 257],
    /// For each instruction, whether it's in the set being made: so it's
    /// as long as the program, and each instruction in a state is less.
    seen: List<bool>,
    /// The next states, a row of `stride` for each state: `UNKNOWN`, or a
    /// state's id, or `TAG` more than a match state's, each with its row in
    /// the table.
    trans: List<
        { v: usize | v >= UNKNOWN
            || (v < TAG && v + stride <= trans.len())
            || (v >= TAG && v - TAG + stride <= trans.len()) },
    >,
    /// Each state, by its row.
    states: List<State<{ p: usize | p < seen.len() }>>,
    /// Each state's id, by its flags and instructions.
    map: Map<List<usize>, usize>,
    /// The start states by what's before the place: the start, a word
    /// byte, or another byte. `UNKNOWN` if not made.
    begin: [usize; 3],
    /// What a set is made in: the instructions to visit, those visited,
    /// the set being made, and the one it's made from.
    stack: List<{ p: usize | p < seen.len() }>,
    visited: List<{ p: usize | p < seen.len() }>,
    set: List<{ p: usize | p < seen.len() }>,
    from: List<{ p: usize | p < seen.len() }>,
    /// The words the states take, and how many they may.
    words_used: usize,
    full: { f: usize | f <= MOST },
    /// How many times the table's been cleared, the states made since it
    /// last was, and the bytes searched since then, of the searches done.
    clears: u32,
    made: u64,
    searched: u64,
    /// Where the search going on had got to when the table was cleared.
    since: usize,
    /// Whether it's given up, for good.
    gave_up: bool,
}

impl Dfa {
    /// A DFA for no program, which allocates nothing.
    pub fn none() -> Dfa with {} {
        Dfa {
            id: 0,
            first: true,
            starts: false,
            words: false,
            stride: 1,
            class: [0; 256],
            rep: [END; 257],
            seen: List::new(),
            trans: List::new(),
            states: List::new(),
            map: Map::new(),
            begin: [UNKNOWN; 3],
            stack: List::new(),
            visited: List::new(),
            set: List::new(),
            from: List::new(),
            words_used: 0,
            full: FULL,
            clears: 0,
            made: 0,
            searched: 0,
            since: 0,
            gave_up: false,
        }
    }

    /// A DFA for `prog`, of the regex whose fingerprint is `id`: of the
    /// leftmost-first match if `first`, of every match if not, whose states
    /// may take `full` words.
    pub fn new(id: u64, prog: &Prog, first: bool, full: { f: usize | f <= MOST }) -> Dfa
    with alloc
    {
        let mut starts = false;
        let mut words = false;
        // Where a class starts: at each range's first byte and after its
        // last.
        let mut cut: [bool; 257] = [false; 257];
        for inst in prog.insts.iter() {
            match inst {
                Inst::Range(lo, hi, _) => {
                    cut[*lo as usize] = true;
                    cut[*hi as usize + 1] = true;
                },
                Inst::Ranges(ts) => {
                    for t in ts.iter() {
                        cut[t.lo as usize] = true;
                        cut[t.hi as usize + 1] = true;
                    }
                },
                Inst::Look(Look::Start, _) => starts = true,
                Inst::Look(Look::Word, _) | Inst::Look(Look::NotWord, _) => words = true,
                Inst::Look(Look::End, _) | Inst::Match | Inst::Split(_, _) => {},
            }
        }
        if words {
            // A word byte and one that isn't go to different states.
            cut[b'0' as usize] = true;
            cut[b'9' as usize + 1] = true;
            cut[b'A' as usize] = true;
            cut[b'Z' as usize + 1] = true;
            cut[b'_' as usize] = true;
            cut[b'_' as usize + 1] = true;
            cut[b'a' as usize] = true;
            cut[b'z' as usize + 1] = true;
        }
        // Each byte's class, counted from 0, and a byte of each.
        let mut of: [usize; 256] = [0; 256];
        let mut rep: [usize; 257] = [END; 257];
        rep[0] = 0;
        let mut n: usize = 0;
        let mut b: usize = 1;
        while b < 256 invariant n < b && b <= 256 {
            if cut[b] {
                n = n + 1;
                rep[n] = b;
            }
            of[b] = n;
            b = b + 1;
        }
        // The classes are `0` to `n`, and the end's column is after them.
        let stride = n + 2;
        rep[stride - 1] = END;
        // Made whole, as a list's refinement that names `seen` isn't proved
        // again of no elements when `seen` changes.
        let mut dfa = Dfa {
            id,
            first,
            starts,
            words,
            stride,
            class: [0; 256],
            rep,
            seen: List::filled(prog.insts.len(), false),
            trans: List::new(),
            states: List::new(),
            map: Map::new(),
            begin: [UNKNOWN; 3],
            stack: List::new(),
            visited: List::new(),
            set: List::new(),
            from: List::new(),
            words_used: 0,
            full,
            clears: 0,
            made: 0,
            searched: 0,
            since: 0,
            gave_up: false,
        };
        let mut x: usize = 0;
        while x < 256 {
            let k = of[x];
            if k < dfa.stride {
                dfa.class[x] = k;
            }
            x = x + 1;
        }
        dfa.clear();
        dfa
    }

    /// Makes it what `new` makes. A call of its own, as T's C sets each
    /// local of a function to zero where it starts: a `Dfa` made in a
    /// search's function would be 4 KB zeroed at every search.
    pub fn renew(&mut self, id: u64, prog: &Prog, first: bool, full: { f: usize | f <= MOST })
    with alloc
    {
        *self = Dfa::new(id, prog, first, full);
    }

    /// How many instructions the program has.
    #[measure]
    pub fn size(&self) -> usize { self.seen.len() }

    /// Whether it's the DFA of `prog`, of the regex whose fingerprint is
    /// `id`.
    pub fn is_for(&self, id: u64, prog: &Prog) -> bool with {} {
        self.id == id && self.seen.len() == prog.insts.len()
    }

    /// Whether it's given up, and the VM searches in its place.
    pub fn gave_up(&self) -> bool with {} { self.gave_up }

    /// Empties the table but for the dead state's row and `MATCHED`'s, each
    /// of whose next states is the dead state.
    fn clear(&mut self)
    with alloc
    ensures
        self.size() == old(self.size()),
        self.trans.len() == 2 * self.stride,
        self.stride == old(self.stride),
    {
        self.trans = List::new();
        self.states = List::new();
        self.map = Map::new();
        self.begin = [UNKNOWN; 3];
        let rows = 2 * self.stride;
        let mut i: usize = 0;
        while i < rows invariant self.trans.len() == i && i <= rows {
            self.trans.push(UNKNOWN);
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < rows invariant self.trans.len() == rows {
            self.trans.set(j, DEAD);
            j = j + 1;
        }
        self.states.push(State { pcs: List::new(), flags: 0 });
        self.states.push(State { pcs: List::new(), flags: MATCH });
        self.words_used = rows;
    }

    /// Adds to `set` the instruction `pc` and those it leads to without
    /// taking a byte, at a place `have` says, each that isn't in it, in the
    /// order they're visited: those that take a byte, the `Match`es, the
    /// `Split`s and the `Look`s, those that can't be told yet among them,
    /// which aren't followed. Visited again in that order, with what the
    /// byte after the place says, they give the threads in the order the
    /// VM's would be in: visited from what takes a byte alone, a thread that
    /// a `\b` in a loop leads back into the loop would come before the
    /// `Match` after it, as `(?:\B|\w)*` from 1 in `ab` would match to 2,
    /// not 1, as Rust's `regex-automata` found.
    fn close(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        pc: { p: usize | p < self.size() },
        have: Have,
    )
    with alloc
    ensures
        self.size() == old(self.size()),
        self.trans.len() == old(self.trans.len()),
        self.stride == old(self.stride),
    {
        self.stack.push(pc);
        while let Some(p) = self.stack.pop() invariant self.size() == old(self.size())
            && self.trans.len() == old(self.trans.len())
            && self.stride == old(self.stride)
            && prog.insts.len() == self.size()
        {
            if self.seen[p] {
                continue;
            }
            self.seen.set(p, true);
            self.visited.push(p);
            self.set.push(p);
            match &prog.insts[p] {
                Inst::Split(x, y) => {
                    // `y` second, so `x`, and all it leads to, comes first.
                    self.stack.push(*y);
                    self.stack.push(*x);
                },
                Inst::Look(l, x) => {
                    if holds(*l, have) == Some(true) {
                        self.stack.push(*x);
                    }
                },
                Inst::Match | Inst::Range(_, _, _) | Inst::Ranges(_) => {},
            }
        }
    }

    /// Takes from `set` what it needn't keep: if no `Look` in it waits on
    /// the byte after its place, it's never visited again, and the
    /// instructions that take a byte and the `Match`es are all a state
    /// needs, in the order they're in.
    fn trim(&mut self, prog: { q: &Prog | q.insts.len() == self.size() })
    with alloc
    ensures
        self.size() == old(self.size()),
        self.trans.len() == old(self.trans.len()),
        self.stride == old(self.stride),
    {
        for p in self.set.iter() {
            if let Inst::Look(l, _) = &prog.insts[*p] {
                if *l != Look::Start {
                    return;
                }
            }
        }
        self.from.clear();
        for p in self.set.iter() {
            match &prog.insts[*p] {
                Inst::Match | Inst::Range(_, _, _) | Inst::Ranges(_) => self.from.push(*p),
                Inst::Split(_, _) | Inst::Look(_, _) => {},
            }
        }
        swap(&mut self.set, &mut self.from);
    }

    /// Clears `seen` of what was visited making a set.
    fn unsee(&mut self)
    with {}
    ensures
        self.size() == old(self.size()),
        self.trans.len() == old(self.trans.len()),
        self.stride == old(self.stride),
    {
        for p in self.visited.iter() {
            self.seen.set(*p, false);
        }
        self.visited.clear();
    }

    /// The state of the set made, with `flags`: found, or added, the table
    /// cleared first if it's full. `progress` is how far the search has
    /// gone, for whether to give up.
    fn state(
        &mut self,
        flags: u8,
        progress: usize,
    ) -> Result<{ s: usize | s < TAG && s + self.stride <= self.trans.len() }, GaveUp>
    with alloc
    ensures
        self.size() == old(self.size()),
        self.stride == old(self.stride),
    {
        if self.set.is_empty() {
            // The dead state, or `MATCHED`'s, whose rows the table always
            // has.
            let s = if flags & MATCH != 0 { self.stride } else { 0 };
            if s + self.stride <= self.trans.len() {
                return Ok(s);
            }
            return Err(GaveUp {});
        }
        let mut key: List<usize> = List::with_capacity(self.set.len());
        key.push(flags as usize);
        for p in self.set.iter() {
            key.push(*p);
        }
        if let Some(s) = self.map.get(&key) {
            let s = *s;
            if s < TAG && s <= self.trans.len() && self.trans.len() - s >= self.stride {
                return Ok(s);
            }
        }
        if self.words_used >= self.full || self.trans.len() >= self.full {
            self.clears = saturating_add(self.clears, 1);
            let gone = if progress >= self.since { progress - self.since } else { 0 };
            let searched = saturating_add(self.searched, gone as u64);
            if self.clears >= CLEARS && searched / BYTES_PER_STATE < self.made {
                self.gave_up = true;
                return Err(GaveUp {});
            }
            self.clear();
            self.made = 0;
            self.searched = 0;
            self.since = progress;
        }
        let s = self.trans.len();
        let mut i: usize = 0;
        while i < self.stride invariant self.trans.len() == s + i
            && i <= self.stride
            && self.size() == old(self.size())
            && self.stride == old(self.stride)
        {
            self.trans.push(UNKNOWN);
            i = i + 1;
        }
        // Its row, its instructions and its key.
        let used = saturating_add(self.stride, saturating_add(key.len(), key.len()));
        self.words_used = saturating_add(self.words_used, used);
        // The set is the state's now, and the next is made in a new list.
        let pcs = replace(&mut self.set, List::new());
        self.states.push(State { pcs, flags });
        self.map.insert(key, s);
        self.made = saturating_add(self.made, 1);
        Ok(s)
    }

    /// The start state at a place, of the threads from `pc`: at the start
    /// if `ctx` is 0, after a word byte if 1, after another byte if 2. The
    /// one made before, if it's still in the table.
    fn start(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        pc: { p: usize | p < self.size() },
        ctx: usize,
    ) -> Result<{ s: usize | s + self.stride <= self.trans.len() }, GaveUp>
    with alloc
    ensures
        self.size() == old(self.size()),
        self.stride == old(self.stride),
    {
        let i = if ctx > 2 { 2 } else { ctx };
        let s = self.begin[i];
        if s <= self.trans.len() && self.trans.len() - s >= self.stride {
            return Ok(s);
        }
        self.make_start(prog, pc, i)
    }

    /// The start state `start` gives, made.
    fn make_start(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        pc: { p: usize | p < self.size() },
        i: { i: usize | i <= 2 },
    ) -> Result<{ s: usize | s + self.stride <= self.trans.len() }, GaveUp>
    with alloc
    ensures
        self.size() == old(self.size()),
        self.stride == old(self.stride),
    {
        let have = Have { start: i == 0, word_before: i == 1, after: None };
        self.set.clear();
        self.close(prog, pc, have);
        self.unsee();
        self.trim(prog);
        let mut flags: u8 = 0;
        if self.starts && i == 0 {
            flags = START;
        }
        if self.words && i == 1 {
            flags = WORD;
        }
        let s = self.state(flags, 0)?;
        self.begin[i] = s;
        Ok(s)
    }

    /// The next state from the one at `sid`, on a byte of class `c`, or at
    /// the end if `c` is the end's column: found, put in the table, and
    /// given, `TAG` more if it's a match state. `progress` is how far the
    /// search has gone.
    fn next(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        sid: { s: usize | s + self.stride <= self.trans.len() },
        c: { c: usize | c < self.stride },
        progress: usize,
    ) -> Result<
        { v: usize | (v < TAG && v + self.stride <= self.trans.len())
            || (v >= TAG && v < UNKNOWN && v - TAG + self.stride <= self.trans.len()) },
        GaveUp,
    > with alloc ensures self.size() == old(self.size()), self.stride == old(self.stride) {
        if self.trans.len() < 2 * self.stride {
            // The table always has the dead state's row and `MATCHED`'s.
            return Err(GaveUp {});
        }
        let Some(state) = self.states.get(sid / self.stride) else { return Err(GaveUp {}) };
        let flags = state.flags;
        self.from.clear();
        for p in state.pcs.iter() {
            self.from.push(*p);
        }
        let b = self.rep[c];
        let word = b < END && is_word(b as u8);
        // The set at the place, with what the byte after it says.
        let here = Have {
            start: flags & START != 0,
            word_before: flags & WORD != 0,
            after: Some(After { end: b >= END, word }),
        };
        self.set.clear();
        let mut i: usize = 0;
        while i < self.from.len() invariant self.size() == old(self.size())
            && self.stride == old(self.stride)
            && self.trans.len() >= 2 * self.stride
            && sid + self.stride <= self.trans.len()
            && c < self.stride
            && prog.insts.len() == self.size()
        {
            let p = self.from[i];
            self.close(prog, p, here);
            i = i + 1;
        }
        self.unsee();
        swap(&mut self.set, &mut self.from);
        self.set.clear();
        // Each thread of it on the byte, to the set at the place after.
        let there = Have { start: false, word_before: self.words && word, after: None };
        let mut matched = false;
        let mut i: usize = 0;
        while i < self.from.len() invariant self.size() == old(self.size())
            && self.stride == old(self.stride)
            && self.trans.len() >= 2 * self.stride
            && sid + self.stride <= self.trans.len()
            && c < self.stride
            && prog.insts.len() == self.size()
        {
            let p = self.from[i];
            match &prog.insts[p] {
                Inst::Match => {
                    matched = true;
                    if self.first {
                        // The threads after it are less preferred than
                        // the match.
                        break;
                    }
                },
                Inst::Range(lo, hi, x) => {
                    if b < END && *lo as usize <= b && b <= *hi as usize {
                        self.close(prog, *x, there);
                    }
                },
                Inst::Ranges(ts) => {
                    for t in ts.iter() invariant self.size() == old(self.size())
                        && self.stride == old(self.stride)
                        && self.trans.len() >= 2 * self.stride
                        && sid + self.stride <= self.trans.len()
                        && c < self.stride
                        && prog.insts.len() == self.size()
                    {
                        if b < END && t.lo as usize <= b && b <= t.hi as usize {
                            self.close(prog, t.next, there);
                        }
                    }
                },
                Inst::Split(_, _) | Inst::Look(_, _) => {},
            }
            i = i + 1;
        }
        self.unsee();
        if b >= END {
            // No state after the end: only whether a match ends there.
            let v = if matched { TAG + self.stride } else { DEAD };
            self.trans.set(sid + c, v);
            return Ok(v);
        }
        self.trim(prog);
        let mut flags: u8 = 0;
        if matched {
            flags = MATCH;
        }
        if self.words && word {
            flags = flags | WORD;
        }
        let clears = self.clears;
        let s = self.state(flags, progress)?;
        let v = if matched { s + TAG } else { s };
        if self.clears != clears || sid > self.trans.len() || self.trans.len() - sid < self.stride {
            // The table was cleared, and the state at `sid` with it.
            return Ok(v);
        }
        self.trans.set(sid + c, v);
        Ok(v)
    }

    /// Where the first match in `hay` from `from` on of the program from
    /// `pc` ends, a match starting anywhere from `from` on: the
    /// leftmost-first's end, or, if `earliest`, the first seen, where the
    /// search stops.
    pub fn forward(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        pc: { p: usize | p < self.size() },
        hay: &[u8],
        from: { f: usize | f <= hay.len() },
        earliest: bool,
    ) -> Result<Option<{ e: usize | e >= from && e <= hay.len() }>, GaveUp> with alloc {
        self.since = 0;
        let ctx = if from == 0 { 0 } else if is_word(hay[from - 1]) { 1 } else { 2 };
        let mut sid: usize = self.start(prog, pc, ctx)?;
        let mut last: Option<{ e: usize | e >= from && e <= hay.len() }> = None;
        let mut pos = from;
        while pos < hay.len() invariant sid + self.stride <= self.trans.len()
            && pos >= from
            && prog.insts.len() == self.size()
        {
            let c = self.class[hay[pos] as usize];
            let v = self.trans[sid + c];
            if v < TAG {
                sid = v;
                pos = pos + 1;
                continue;
            }
            let v = if v >= UNKNOWN { self.next(prog, sid, c, pos - from)? } else { v };
            if v < TAG {
                sid = v;
            } else if v == DEAD {
                self.done(pos - from);
                return Ok(last);
            } else {
                // A match ends at `pos`, before the byte.
                last = Some(pos);
                if earliest {
                    self.done(pos - from);
                    return Ok(last);
                }
                sid = v - TAG;
            }
            pos = pos + 1;
        }
        let c = self.stride - 1;
        let v = self.trans[sid + c];
        let v = if v >= UNKNOWN { self.next(prog, sid, c, hay.len() - from)? } else { v };
        if v >= TAG && v != DEAD {
            last = Some(hay.len());
        }
        self.done(hay.len() - from);
        Ok(last)
    }

    /// Where the match in `hay` that ends at `end` starts, of the reversed
    /// program from `pc`: the first place from `at` on that one does.
    pub fn reverse(
        &mut self,
        prog: { q: &Prog | q.insts.len() == self.size() },
        pc: { p: usize | p < self.size() },
        hay: &[u8],
        at: { a: usize | a <= hay.len() },
        end: { e: usize | e >= at && e <= hay.len() },
    ) -> Result<Option<{ s: usize | s >= at && s <= end }>, GaveUp> with alloc {
        self.since = 0;
        let ctx = if end == hay.len() { 0 } else if is_word(hay[end]) { 1 } else { 2 };
        let mut sid: usize = self.start(prog, pc, ctx)?;
        let mut last: Option<{ s: usize | s >= at && s <= end }> = None;
        let mut pos = end;
        while pos > at invariant sid + self.stride <= self.trans.len()
            && pos >= at
            && pos <= end
            && prog.insts.len() == self.size()
        {
            let c = self.class[hay[pos - 1] as usize];
            let v = self.trans[sid + c];
            if v < TAG {
                sid = v;
                pos = pos - 1;
                continue;
            }
            let v = if v >= UNKNOWN { self.next(prog, sid, c, end - pos)? } else { v };
            if v < TAG {
                sid = v;
            } else if v == DEAD {
                self.done(end - pos);
                return Ok(last);
            } else {
                // A match starts at `pos`, after the byte.
                last = Some(pos);
                sid = v - TAG;
            }
            pos = pos - 1;
        }
        // What's before `at` says whether a match starts there.
        let c = if at == 0 { self.stride - 1 } else { self.class[hay[at - 1] as usize] };
        let v = self.trans[sid + c];
        let v = if v >= UNKNOWN { self.next(prog, sid, c, end - at)? } else { v };
        if v >= TAG && v != DEAD {
            last = Some(at);
        }
        self.done(end - at);
        Ok(last)
    }

    /// Counts the bytes a search went through, since the table was last
    /// cleared.
    fn done(&mut self, progress: usize)
    with {}
    ensures
        self.size() == old(self.size()),
        self.stride == old(self.stride),
    {
        let gone = if progress >= self.since { progress - self.since } else { 0 };
        self.searched = saturating_add(self.searched, gone as u64);
    }
}

/// Whether the place `have` says is where `l` says: `None` if that can't
/// be told until the byte after it is known.
fn holds(l: Look, have: Have) -> Option<bool> with {} {
    match l {
        Look::Start => Some(have.start),
        Look::End => match have.after {
            Some(a) => Some(a.end),
            None => None,
        },
        Look::Word => match have.after {
            Some(a) => Some(a.word != have.word_before),
            None => None,
        },
        Look::NotWord => match have.after {
            Some(a) => Some(a.word == have.word_before),
            None => None,
        },
    }
}

/// Whether `b` is a byte of words, `\w`'s: ASCII's letters and digits,
/// and `_`.
pub fn is_word(b: u8) -> bool with {} {
    (b >= b'0' && b <= b'9') || (b >= b'A' && b <= b'Z') || b == b'_' || (b >= b'a' && b <= b'z')
}

/// Whether `re` matches in `hay`: by the lazy DFA in `cache`, or the VM if
/// it gives up.
pub fn is_match(re: &Regex, cache: &mut Cache, hay: &[u8]) -> bool with alloc {
    if let Some(l) = &re.lits {
        if l.exact {
            return l.find(hay, 0).is_some();
        }
    }
    // Where a match can first start: none if no needle every match holds
    // is ahead.
    let mut needle: Option<usize> = None;
    let Some(from) = next_start(re, hay, 0, &mut needle) else { return false };
    let prog = &re.nfa.prog;
    if !cache.fwd.is_for(re.id, prog) {
        cache.fwd.renew(re.id, prog, true, cache.full);
    }
    if !cache.fwd.gave_up() && cache.fwd.size() == prog.insts.len() {
        if let Ok(end) = cache.fwd.forward(prog, re.nfa.unanchored, hay, from, true) {
            return end.is_some();
        }
    }
    vm::search(re, cache, hay, 0, true).is_some()
}

/// The first match of `re` in `hay` from `at` on, as `vm::search` finds:
/// where it ends by the lazy DFA in `cache`, and where it starts by the
/// reversed pattern's, back from there; or by the VM if either gives up.
pub fn find(
    re: &Regex,
    cache: &mut Cache,
    hay: &[u8],
    at: { a: usize | a <= hay.len() },
) -> Option<{ m: Match | m.end <= hay.len() }> with alloc {
    if let Some(l) = &re.lits {
        if l.exact {
            return match l.find(hay, at) {
                Some(m) => Some(m),
                None => None,
            };
        }
    }
    let mut needle: Option<usize> = None;
    let Some(from) = next_start(re, hay, at, &mut needle) else { return None };
    let prog = &re.nfa.prog;
    if !cache.fwd.is_for(re.id, prog) {
        cache.fwd.renew(re.id, prog, true, cache.full);
    }
    let rprog = &re.rev.prog;
    if !cache.rev.is_for(re.id, rprog) {
        cache.rev.renew(re.id, rprog, false, cache.full);
    }
    if !cache.fwd.gave_up()
        && !cache.rev.gave_up()
        && cache.fwd.size() == prog.insts.len()
        && cache.rev.size() == rprog.insts.len()
    {
        match cache.fwd.forward(prog, re.nfa.unanchored, hay, from, false) {
            Ok(None) => return None,
            // No match starts before `from`, so the reverse needn't go
            // back past it.
            Ok(Some(end)) => match cache.rev.reverse(rprog, re.rev.start, hay, from, end) {
                Ok(Some(start)) => return Some(Match { start, end }),
                Ok(None) | Err(_) => {},
            },
            Err(_) => {},
        }
    }
    vm::search(re, cache, hay, at, false)
}
