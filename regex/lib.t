//! Regular expressions, matched on bytes.
//!
//! ```
//! use regex::Regex;
//!
//! let re = Regex::new("fn [a-z_]+\\(").unwrap();
//! let m = re.find(b"pub fn main() {}").unwrap();
//! assert_eq(&(m.start, m.end), &(4, 12));
//! assert(!re.is_match(b"let x = 1;"));
//! ```
//!
//! A haystack is bytes, which needn't be UTF-8: a char of the pattern, `.`
//! and a class each match the UTF-8 of one char, and nothing else, so `.`
//! doesn't match a byte that isn't part of a char's UTF-8. The syntax is
//! Rust's `regex`'s, less some of it:
//!
//! - a char stands for itself, but for `\ . [ ] ( ) | * + ? { } ^ $`,
//!   which `\` makes stand for themselves, as it does any ASCII that isn't
//!   a letter or digit; `\n`, `\t`, `\r`, `\f`, `\v` and `\a` are what they
//!   are in Rust, and `\x7F`, `\u00E9` and `\x{1F600}` are a char by its
//!   value;
//! - `.` is any char but `\n`;
//! - `[abc]` is any of them, `[a-z]` any from `a` to `z`, `[^abc]` any but
//!   them, with escapes, `\d`, and POSIX's ASCII classes, `[[:alpha:]]`, in
//!   them;
//! - `\d`, `\s` and `\w` are ASCII's digits, spaces (`\t` to `\r`, and ` `)
//!   and word bytes (letters, digits and `_`), and `\D`, `\S` and `\W`
//!   every char that isn't;
//! - `^` and `$` are the start and end of the haystack, `\b` a place
//!   with a word byte on one side and not on the other, the start and end
//!   counting as not, and `\B` any other place, between two bytes of one
//!   char too, as Rust's `(?-u:\B)` is;
//! - `ab` is `a` then `b`, `a|b` either, `a` preferred, and `(a)` and
//!   `(?:a)` are `a`;
//! - `a*`, `a+`, `a?`, `a{2}`, `a{2,}` and `a{2,5}` are as many `a`s as
//!   can be, and `a*?`, `a+?`, `a??` and `a{2,5}?` as few;
//! - `(?i)` makes ASCII's letters match in either case to the end of the
//!   group it's in, `(?-i)` stops it, and `(?i:a)` is `a` in either case.
//!
//! Letters other than ASCII's have one case here, as do Unicode's classes,
//! which aren't here, and there are no captures, no `(?m)`, `(?s)` or
//! `(?x)`, and no `&&` or nesting in classes.
//!
//! A pattern is compiled to an NFA. A `Cache` runs it as a lazy DFA, as
//! Rust's `regex-automata`'s `hybrid` does: the NFA's threads at a place
//! are made a state the first time a search reaches them, and a byte then
//! costs a look into a table. It finds where a match ends, and the
//! reversed pattern's DFA, back from there, where it starts. The states
//! take up to 4 MB, or what `Cache::with_capacity` says, and are emptied
//! when they'd take more; emptied too often, with too few bytes searched
//! for each state made, the DFA gives up on the regex, and a Pike VM
//! searches, as it does for `Regex`'s own methods, which have no cache: the
//! time it takes is at most the program's length times the haystack's,
//! whatever the pattern. Before either runs, the literals every match holds
//! are looked for, eight bytes at a time (`literal`): the search runs only
//! from where one starts every match, not at all where the pattern is
//! nothing but them, and only from a byte a match can start with otherwise.
//! Where they match, they match where Rust's `regex` does, which
//! `tests/differential/` checks on random patterns. Each index into the
//! program, the DFA's table and the haystack is proved, and nothing in it
//! panics: what can't be is an `Error`.

mod class;
mod compile;
mod dfa;
mod error;
mod literal;
mod parse;
mod vm;

export use error::{Error, Kind};
export use vm::Cache;

use compile::Nfa;
use core::num::wrapping_mul;
use literal::{Bytes, Literals};

/// Where a match is in the haystack: from byte `start` up to byte `end`.
#[derive(Copy, Discard, Debug, Eq, Send, Sync)]
export struct Match { export start: usize, export end: { e: usize | e >= start } }

/// How a pattern is read.
#[derive(Copy, Discard, Send, Sync)]
export struct Options {
    /// Whether ASCII's letters match in either case, as `(?i)` at the start
    /// says.
    export ignore_case: bool,
}

impl Options {
    /// As `Regex::new` reads a pattern.
    export fn new() -> Options { Options { ignore_case: false } }
}

/// A compiled pattern: its NFA, reversed too, and what's looked for before
/// it's run.
#[derive(Discard, Send, Sync)]
export struct Regex {
    nfa: Nfa,
    /// The NFA of the pattern reversed, which finds where a match starts
    /// from where it ends.
    rev: Nfa,
    /// Needles every match holds, or starts with, if it has some.
    lits: Option<Literals>,
    /// The bytes a match can start with, if it can't be empty.
    first: Option<Bytes>,
    /// A fingerprint of the pattern and how it's read, by which a `Cache`
    /// knows whether its DFAs are this regex's.
    id: u64,
}

impl Regex {
    /// Compiles `pattern`, or says what's wrong with it.
    export fn new(pattern: &str) -> Result<Regex, Error> with alloc {
        Regex::with_options(pattern, Options::new())
    }

    /// Compiles `pattern`, read as `options` say.
    export fn with_options(pattern: &str, options: Options) -> Result<Regex, Error> with alloc {
        let node = parse::parse(pattern, options.ignore_case)?;
        let nfa = match compile::compile(&node, false) {
            Ok(nfa) => nfa,
            Err(kind) => return Err(Error::new(0, kind)),
        };
        let rev = match compile::compile(&node, true) {
            Ok(rev) => rev,
            Err(kind) => return Err(Error::new(0, kind)),
        };
        let lits = literal::literals(&node);
        let first = literal::first_bytes(&nfa);
        let id = fingerprint(pattern, options.ignore_case);
        Ok(Regex { nfa, rev, lits, first, id })
    }

    /// Whether it matches somewhere in `hay`. The VM searches, as a DFA
    /// made for one search costs more than it saves: a `Cache` keeps one.
    export fn is_match(&self, hay: &[u8]) -> bool with alloc {
        vm::search(self, &mut Cache::new(), hay, 0, true).is_some()
    }

    /// The first match in `hay`: the leftmost, and of those the one the
    /// pattern prefers, as Perl's regexes and Rust's choose. The VM
    /// searches, as for `is_match`.
    export fn find(&self, hay: &[u8]) -> Option<{ m: Match | m.end <= hay.len() }> with alloc {
        vm::search(self, &mut Cache::new(), hay, 0, false)
    }

    /// The first match in `hay` that starts at `at` or after it. `^` is
    /// still the start of `hay`, and `\b` sees the byte before `at`. The
    /// VM searches, as for `is_match`.
    export fn find_at(
        &self,
        hay: &[u8],
        at: { a: usize | a <= hay.len() },
    ) -> Option<{ m: Match | m.end <= hay.len() }> with alloc {
        vm::search(self, &mut Cache::new(), hay, at, false)
    }

    /// A place in `hay`, from `at` on, that every match ends at or after:
    /// no part of `hay` from `at` on that ends before it, `hay[a..b]` with
    /// `at <= a` and `b <` the place, has a match of its own. `None` if no
    /// part from `at` on has one. It's where a literal every match holds
    /// is next, or a byte a match can start with, found without the VM, a
    /// tenth of a nanosecond a byte for a literal: so a grep need look for
    /// a match only in the line it's in, and those after. If the pattern
    /// has neither, it's `at`.
    export fn candidate(
        &self,
        hay: &[u8],
        at: { a: usize | a <= hay.len() },
    ) -> Option<{ c: usize | c >= at && c <= hay.len() }> with {} {
        if let Some(l) = &self.lits {
            return match l.find(hay, at) {
                Some(m) => Some(m.start),
                None => None,
            };
        }
        if let Some(f) = &self.first {
            return match f.find(hay, at) {
                Some(i) => Some(i),
                None => None,
            };
        }
        Some(at)
    }
}

/// A fingerprint of `pattern`, read as `ignore_case` says: its length,
/// and FNV-1a's hash of it, mixed.
fn fingerprint(pattern: &str, ignore_case: bool) -> u64 with {} {
    let mut h: u64 = 14695981039346656037;
    for b in pattern.as_bytes().iter() {
        h = wrapping_mul(h ^ *b as u64, 1099511628211);
    }
    h = h ^ pattern.len() as u64;
    if ignore_case {
        h = h ^ 6148914691236517205;
    }
    // The last bytes moved through the rest, as splitmix64's end does.
    h = wrapping_mul(h ^ (h >> 30), 13787848793156543929);
    h = wrapping_mul(h ^ (h >> 27), 10723151780598845931);
    h ^ (h >> 31)
}
