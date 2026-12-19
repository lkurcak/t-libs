//! Sets of chars, and the bytes that spell them in UTF-8.
//!
//! A class is a list of ranges of Unicode scalar values. A pattern's
//! classes, its literals, `.`, `\d` and `[a-zé]`, are all one: a literal is
//! a class of one char. The compiler matches a class on bytes, as the
//! sequences of byte ranges `sequences` splits it into, each as long as the
//! UTF-8 of the chars it holds.

use alloc::list::List;

/// The greatest Unicode scalar value.
pub const MAX: u32 = 0x10FFFF;

/// The chars from `lo` to `hi`, both in.
#[derive(Copy, Discard)]
pub struct Span { lo: { l: u32 | l <= MAX }, hi: { h: u32 | h >= lo && h <= MAX } }

/// A set of chars: ranges of scalar values. `canon` sorts them and joins
/// those that touch, which `negate` and `sequences` count on.
#[derive(Discard)]
pub struct Class { spans: List<Span> }

/// Bytes in UTF-8 that spell some chars: a byte from `lo[0]` to `hi[0]`,
/// then one from `lo[1]` to `hi[1]`, and so on, `len` of them. Every byte
/// string the sequence takes is the UTF-8 of a char of the class, and each
/// such char's UTF-8 is taken by exactly one of a class's sequences.
#[derive(Copy, Discard)]
pub struct Seq { len: { n: usize | n >= 1 && n <= 4 }, lo: [u8; 4], hi: [u8; 4] }

impl Seq {
    /// How many bytes it takes.
    #[measure]
    pub fn len(&self) -> usize { self.len }

    /// The range of the first byte.
    pub fn first(&self) -> (u8, u8) with {} { (self.lo[0], self.hi[0]) }

    /// The range of the `i`th byte.
    pub fn range(&self, i: { i: usize | i < self.len() }) -> (u8, u8) with {} {
        (self.lo[i], self.hi[i])
    }
}

impl Class {
    /// No chars.
    pub fn empty() -> Class with {} { Class { spans: List::new() } }

    /// The one char `c`.
    pub fn one(c: char) -> Class with alloc {
        let mut k = Class::empty();
        k.add(c, c);
        k
    }

    /// Every char but `\n`, what `.` matches.
    pub fn dot() -> Class with alloc {
        let mut k = Class::empty();
        k.add_values(0, 9);
        k.add_values(11, MAX);
        k
    }

    /// Adds the chars from `lo` to `hi`, if `lo` isn't after `hi`.
    pub fn add(&mut self, lo: char, hi: char) with alloc {
        self.add_values(lo as u32, hi as u32);
    }

    /// Adds the chars whose values are from `lo` to `hi`. Values in UTF-16's
    /// surrogates, which aren't chars, are taken out by `sequences`.
    pub fn add_values(&mut self, lo: u32, hi: u32) with alloc {
        if lo <= hi && hi <= MAX {
            self.spans.push(Span { lo, hi });
        }
    }

    /// Adds every char of `other`.
    pub fn union(&mut self, other: &Class) with alloc {
        for s in other.spans.iter() {
            self.spans.push(*s);
        }
    }

    /// Its spans in order, those that overlap or touch made one.
    pub fn canon(&mut self) with alloc {
        // Insertion sort, by where each starts: a pattern's classes have
        // few spans.
        let n = self.spans.len();
        let mut i: usize = 1;
        while i < n invariant n == self.spans.len() {
            let mut j = i;
            while j > 0 && self.spans[j - 1].lo > self.spans[j].lo invariant n == self.spans.len()
                && j < n
            {
                self.spans.swap(j - 1, j);
                j = j - 1;
            }
            i = i + 1;
        }
        let mut out: List<Span> = List::new();
        for s in self.spans.iter() {
            let s = *s;
            let k = out.len();
            if k > 0 {
                let last = out[k - 1];
                // `s` starts at or after `last`, so it's joined to it if it
                // starts no further than one past its end.
                if s.lo <= last.hi || s.lo - last.hi == 1 {
                    if s.hi > last.hi {
                        out.set(k - 1, Span { lo: last.lo, hi: s.hi });
                    }
                    continue;
                }
            }
            out.push(s);
        }
        self.spans = out;
    }

    /// Every char it hasn't, and none it has. It must be `canon`.
    pub fn negate(&mut self) with alloc {
        let mut out: List<Span> = List::new();
        // The least value not yet taken by a span, or `None` once one has
        // gone to the end.
        let mut next: Option<{ v: u32 | v <= MAX }> = Some(0);
        for s in self.spans.iter() {
            if let Some(v) = next {
                if s.lo > v {
                    out.push(Span { lo: v, hi: s.lo - 1 });
                }
            }
            next = if s.hi < MAX { Some(s.hi + 1) } else { None };
        }
        if let Some(v) = next {
            out.push(Span { lo: v, hi: MAX });
        }
        self.spans = out;
    }

    /// Adds each ASCII letter's other case: `ignore_case`, which knows no
    /// other letters. Then it's `canon`.
    pub fn fold(&mut self) with alloc {
        let n = self.spans.len();
        let mut i: usize = 0;
        while i < n invariant n <= self.spans.len() {
            let s = self.spans[i];
            // The lower-case letters in it, as upper case, and the
            // upper-case ones as lower.
            let lo = if s.lo > 0x61 { s.lo } else { 0x61 };
            let hi = if s.hi < 0x7A { s.hi } else { 0x7A };
            if lo <= hi {
                self.spans.push(Span { lo: lo - 32, hi: hi - 32 });
            }
            let lo = if s.lo > 0x41 { s.lo } else { 0x41 };
            let hi = if s.hi < 0x5A { s.hi } else { 0x5A };
            if lo <= hi {
                self.spans.push(Span { lo: lo + 32, hi: hi + 32 });
            }
            i = i + 1;
        }
        self.canon();
    }

    /// The sequences of byte ranges that spell its chars in UTF-8, as in
    /// Rust's `regex-syntax`, `utf8::Utf8Sequences`. A span is split until
    /// each piece's chars are all as long in UTF-8, and each of their bytes
    /// but the first goes through the whole range of continuation bytes
    /// below where their first bytes differ: then the bytes of its least
    /// char and of its greatest, one by one, are the ranges.
    pub fn sequences(&self) -> List<Seq> with alloc {
        let mut out: List<Seq> = List::new();
        let mut todo: List<Span> = List::new();
        let mut i = self.spans.len();
        // Last first, so the least comes off the stack first.
        while i > 0 {
            i = i - 1;
            todo.push(self.spans[i]);
        }
        while let Some(s) = todo.pop() {
            let lo = s.lo;
            let hi = s.hi;
            if lo < 0xE000 && hi > 0xD7FF {
                // It has surrogates, which aren't chars: what's after them
                // and what's before.
                if hi >= 0xE000 {
                    todo.push(Span { lo: 0xE000, hi });
                }
                if lo <= 0xD7FF {
                    todo.push(Span { lo, hi: 0xD7FF });
                }
            } else if lo <= 0x7F && hi > 0x7F {
                todo.push(Span { lo: 0x80, hi });
                todo.push(Span { lo, hi: 0x7F });
            } else if lo <= 0x7FF && hi > 0x7FF {
                todo.push(Span { lo: 0x800, hi });
                todo.push(Span { lo, hi: 0x7FF });
            } else if lo <= 0xFFFF && hi > 0xFFFF {
                todo.push(Span { lo: 0x10000, hi });
                todo.push(Span { lo, hi: 0xFFFF });
            } else if hi <= 0x7F {
                // ASCII: one byte, whatever the range.
                let (a, _) = encode(lo);
                let (b, _) = encode(hi);
                out.push(Seq { len: 1, lo: a, hi: b });
            } else if !split(&mut todo, lo, hi, 0x40)
                && !split(&mut todo, lo, hi, 0x1000)
                && !split(&mut todo, lo, hi, 0x40000)
            {
                let (a, n) = encode(lo);
                let (b, _) = encode(hi);
                out.push(Seq { len: n, lo: a, hi: b });
            }
        }
        out
    }
}

/// Splits `lo..=hi` in two onto `todo` where it goes past a block of `size`
/// values, the values its last byte, or last two or three, go through, if
/// it starts after the start of one or ends before the end of one. Gives
/// whether it did.
fn split(
    todo: &mut List<Span>,
    lo: { l: u32 | l <= MAX },
    hi: { h: u32 | h >= lo && h <= MAX },
    size: { z: u32 | z == 0x40 || z == 0x1000 || z == 0x40000 },
) -> bool with alloc {
    // Where the block `lo` is in starts.
    let base = lo - lo % size;
    if hi - base < size {
        // `lo` and `hi` are in one block: their last bytes, or the last
        // few, differ, and those before are the same.
        return false;
    }
    if lo != base {
        // From `lo` to the end of its block, then the rest.
        let end = base + (size - 1);
        todo.push(Span { lo: end + 1, hi });
        todo.push(Span { lo, hi: end });
        return true;
    }
    let top = hi - hi % size;
    if hi - top != size - 1 {
        // Whole blocks up to the one `hi` is in, then that one's start
        // to `hi`.
        todo.push(Span { lo: top, hi });
        todo.push(Span { lo, hi: top - 1 });
        return true;
    }
    false
}

/// The UTF-8 of the char whose value is `c`, and how many bytes it is.
fn encode(c: { c: u32 | c <= MAX }) -> ([u8; 4], { n: usize | n >= 1 && n <= 4 }) with {} {
    let mut b: [u8; 4] = [0; 4];
    if c <= 0x7F {
        b[0] = c as u8;
        (b, 1)
    } else if c <= 0x7FF {
        b[0] = (0xC0 + c / 0x40) as u8;
        b[1] = (0x80 + c % 0x40) as u8;
        (b, 2)
    } else if c <= 0xFFFF {
        b[0] = (0xE0 + c / 0x1000) as u8;
        b[1] = (0x80 + c / 0x40 % 0x40) as u8;
        b[2] = (0x80 + c % 0x40) as u8;
        (b, 3)
    } else {
        b[0] = (0xF0 + c / 0x40000) as u8;
        b[1] = (0x80 + c / 0x1000 % 0x40) as u8;
        b[2] = (0x80 + c / 0x40 % 0x40) as u8;
        b[3] = (0x80 + c % 0x40) as u8;
        (b, 4)
    }
}
