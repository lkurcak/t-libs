//! What's wrong with a pattern.

use core::fmt::{Display, Write};

/// What's wrong with a pattern, and where.
#[derive(Copy, Discard, Debug, Eq, Send, Sync)]
export struct Error { at: usize, kind: Kind }

/// What's wrong with a pattern.
#[derive(Copy, Discard, Debug, Eq, Send, Sync)]
export enum Kind {
    /// A `(` with no `)` after it.
    UnclosedGroup,
    /// A `)` with no `(` before it.
    UnopenedGroup,
    /// A `[` with no `]` after it.
    UnclosedClass,
    /// A `[` in a class that doesn't start one of POSIX's, `[:alpha:]`, or
    /// one whose name is none of theirs.
    BadClass,
    /// A range in a class that ends before it starts, `[z-a]`, or ends
    /// with a class, `[a-\d]`.
    BadRange,
    /// `*`, `+`, `?` or a count with nothing before it to repeat, or after
    /// another: `*a`, `a**`.
    NothingToRepeat,
    /// A `{` that isn't a count, `{m}`, `{m,}` or `{m,n}`, or one whose
    /// most is less than its least.
    BadCount,
    /// A count over 1000.
    CountTooBig,
    /// A `\` at the end, or before a letter or digit that means nothing,
    /// or a `\x` or `\u` that isn't a char.
    BadEscape,
    /// A flag in `(?..)` that isn't `i` or `-`.
    BadFlag,
    /// Groups more than 250 deep.
    TooDeep,
    /// A pattern that compiles to more than a million instructions, as
    /// counts of counts can: `(a{1000}){1000}`.
    TooBig,
}

impl Error {
    /// What's wrong at byte `at` of the pattern.
    pub fn new(at: usize, kind: Kind) -> Error with {} { Error { at, kind } }

    /// Where in the pattern, in bytes.
    export fn at(&self) -> usize { self.at }

    /// What's wrong.
    export fn kind(&self) -> Kind { self.kind }
}

impl Display for Error {
    fn fmt<W: Write>(&self, w: &mut W) -> Result<(), W::Error> with W::e {
        w.write_str(match self.kind {
            Kind::UnclosedGroup => "a `(` with no `)`",
            Kind::UnopenedGroup => "a `)` with no `(`",
            Kind::UnclosedClass => "a `[` with no `]`",
            Kind::BadClass => "a class that isn't one: write `\\[` for a `[` in a class",
            Kind::BadRange => "a range that ends before it starts",
            Kind::NothingToRepeat => "nothing to repeat",
            Kind::BadCount => "a count that isn't `{m}`, `{m,}` or `{m,n}` with `m` <= `n`",
            Kind::CountTooBig => "a count over 1000",
            Kind::BadEscape => "an escape that means nothing",
            Kind::BadFlag => "a flag that isn't `i`",
            Kind::TooDeep => "groups nested more than 250 deep",
            Kind::TooBig => "a pattern too big to compile",
        })?;
        w.write_str(" at byte ")?;
        self.at.fmt(w)
    }
}
