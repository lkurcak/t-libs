//! Regular expressions, matched on bytes.
//!
//! ```text
//! let re = Regex::new("fn [a-z_]+\\(").unwrap();
//! re.find(b"pub fn main() {}")   // Some(Match { start: 4, end: 12 })
//! re.is_match(b"let x = 1;")     // false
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
//! A pattern is compiled to an NFA, which a Pike VM runs: the time a search
//! takes is at most the program's length times the haystack's, whatever
//! the pattern. Before it's run, the literals every match holds are looked
//! for, eight bytes at a time (`literal`): the VM runs only from where one
//! starts every match, not at all where the pattern is nothing but them,
//! and only from a byte a match can start with otherwise. Where they match,
//! they match where Rust's `regex` does, which `tests/differential/` checks
//! on random patterns. Each index into the program, and into the haystack,
//! is proved, and nothing in it panics: what can't be is an `Error`.

mod class;
mod compile;
mod error;
mod literal;
mod parse;
mod vm;

export use error::{Error, Kind};
export use vm::Cache;

use compile::Nfa;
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

/// A compiled pattern: its NFA, and what's looked for before it's run.
#[derive(Discard, Send, Sync)]
export struct Regex {
    nfa: Nfa,
    /// Needles every match holds, or starts with, if it has some.
    lits: Option<Literals>,
    /// The bytes a match can start with, if it can't be empty.
    first: Option<Bytes>,
}

impl Regex {
    /// Compiles `pattern`, or says what's wrong with it.
    export fn new(pattern: &str) -> Result<Regex, Error> with alloc {
        Regex::with_options(pattern, Options::new())
    }

    /// Compiles `pattern`, read as `options` say.
    export fn with_options(pattern: &str, options: Options) -> Result<Regex, Error> with alloc {
        let node = parse::parse(pattern, options.ignore_case)?;
        match compile::compile(&node) {
            Ok(nfa) => {
                let lits = literal::literals(&node);
                let first = literal::first_bytes(&nfa);
                Ok(Regex { nfa, lits, first })
            },
            Err(kind) => Err(Error::new(0, kind)),
        }
    }

    /// Whether it matches somewhere in `hay`.
    export fn is_match(&self, hay: &[u8]) -> bool with alloc { Cache::new().is_match(self, hay) }

    /// The first match in `hay`: the leftmost, and of those the one the
    /// pattern prefers, as Perl's regexes and Rust's choose.
    export fn find(&self, hay: &[u8]) -> Option<{ m: Match | m.end <= hay.len() }> with alloc {
        Cache::new().find_at(self, hay, 0)
    }

    /// The first match in `hay` that starts at `at` or after it. `^` is
    /// still the start of `hay`, and `\b` sees the byte before `at`.
    export fn find_at(
        &self,
        hay: &[u8],
        at: { a: usize | a <= hay.len() },
    ) -> Option<{ m: Match | m.end <= hay.len() }> with alloc {
        Cache::new().find_at(self, hay, at)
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
