//! A pattern, parsed: what the compiler takes.

use alloc::boxed::Box;
use alloc::list::List;
use crate::class::{Class, MAX};
use crate::error::{Error, Kind};

/// What a pattern says.
#[derive(Discard)]
pub enum Node {
    /// The empty string.
    Empty,
    /// One char of the class.
    Class(Class),
    /// A place in the haystack, which takes nothing.
    Look(Look),
    /// Each in turn.
    Concat(List<Node>),
    /// One of them, the first that leads to a match preferred.
    Alt(List<Node>),
    /// The node, again and again.
    Repeat(Repeat),
}

impl Node {
    /// Whether it can match the empty string.
    pub fn can_be_empty(&self) -> bool with {} {
        match self {
            Node::Empty | Node::Look(_) => true,
            Node::Class(_) => false,
            Node::Concat(items) => {
                for n in items.iter() {
                    if !n.can_be_empty() {
                        return false;
                    }
                }
                true
            },
            Node::Alt(items) => {
                for n in items.iter() {
                    if n.can_be_empty() {
                        return true;
                    }
                }
                false
            },
            Node::Repeat(r) => r.min == 0 || r.node.can_be_empty(),
        }
    }
}

/// A place, `^`, `$`, `\b` or `\B`.
#[derive(Copy, Discard, Eq, Send, Sync)]
pub enum Look {
    /// The start of the haystack.
    Start,
    /// Its end.
    End,
    /// Between a word byte and one that isn't, in either order, or a word
    /// byte and the start or end.
    Word,
    /// Anywhere that isn't.
    NotWord,
}

/// `min` to `max` of `node`, `max` none for no end; as many as can be
/// first if `greedy`, as few if not.
#[derive(Discard)]
pub struct Repeat { pub node: Box<Node>, pub min: u32, pub max: Option<u32>, pub greedy: bool }

/// The most a count may say, `{1000}`.
pub const MOST: u32 = 1000;

/// The deepest groups may nest, which keeps the recursion of parsing and
/// compiling, and of dropping what's parsed, shallow.
const DEEPEST: u32 = 250;

/// Parses `pattern`, its letters matched in either case if `ignore_case`.
pub fn parse(pattern: &str, ignore_case: bool) -> Result<Node, Error> with alloc {
    let mut chars: List<char> = List::new();
    let mut offsets: List<usize> = List::new();
    let mut at: usize = 0;
    for c in pattern.chars() {
        chars.push(c);
        offsets.push(at);
        // A char's UTF-8 is in the pattern, so the sum is at most its length.
        at = core::num::saturating_add(at, c.len_utf8());
    }
    let mut p = Parser { chars, offsets, end: pattern.len(), pos: 0, ignore_case };
    let node = p.alt(0)?;
    if p.peek().is_some() {
        // `alt` stops only at the end or at a `)`.
        return Err(Error::new(p.at(), Kind::UnopenedGroup));
    }
    Ok(node)
}

/// Where parsing is.
#[derive(Discard)]
struct Parser {
    /// The pattern's chars.
    chars: List<char>,
    /// Where each starts, in bytes, for errors.
    offsets: List<usize>,
    /// The pattern's length in bytes.
    end: usize,
    /// The next char's index.
    pos: usize,
    /// Whether letters match in either case, here: `(?i)` says so.
    ignore_case: bool,
}

impl Parser {
    /// The next char, if there's one.
    fn peek(&self) -> Option<char> with {} {
        if self.pos < self.chars.len() { Some(self.chars[self.pos]) } else { None }
    }

    /// The char after the next, if there's one.
    fn peek2(&self) -> Option<char> with {} {
        if self.pos < self.chars.len() && self.chars.len() - self.pos > 1 {
            Some(self.chars[self.pos + 1])
        } else {
            None
        }
    }

    /// Goes past the next char.
    fn bump(&mut self) with {} {
        if self.pos < self.chars.len() {
            self.pos = self.pos + 1;
        }
    }

    /// Goes past the next char if it's `c`, and says whether it was.
    fn eat(&mut self, c: char) -> bool with {} {
        if self.peek() == Some(c) {
            self.bump();
            true
        } else {
            false
        }
    }

    /// Where the next char starts in the pattern, in bytes.
    fn at(&self) -> usize with {} {
        if self.pos < self.offsets.len() { self.offsets[self.pos] } else { self.end }
    }

    /// Alternatives, `a|b|c`, up to a `)` or the end.
    fn alt(&mut self, depth: u32) -> Result<Node, Error> with alloc {
        let first = self.concat(depth)?;
        if self.peek() != Some('|') {
            return Ok(first);
        }
        let mut alts: List<Node> = List::new();
        alts.push(first);
        while self.eat('|') {
            alts.push(self.concat(depth)?);
        }
        Ok(Node::Alt(alts))
    }

    /// What follows one after another, up to a `|`, a `)` or the end.
    fn concat(&mut self, depth: u32) -> Result<Node, Error> with alloc {
        let mut items: List<Node> = List::new();
        loop {
            match self.peek() {
                None | Some('|') | Some(')') => break,
                Some(_) => items.push(self.repeat(depth)?),
            }
        }
        if items.len() == 1 {
            if let Some(n) = items.pop() {
                return Ok(n);
            }
        }
        if items.is_empty() { Ok(Node::Empty) } else { Ok(Node::Concat(items)) }
    }

    /// An atom, and what says how many of it: `*`, `+`, `?` or a count,
    /// and a `?` after for as few as can be.
    fn repeat(&mut self, depth: u32) -> Result<Node, Error> with alloc {
        let node = self.atom(depth)?;
        let at = self.at();
        let (min, max) = match self.peek() {
            Some('*') => {
                self.bump();
                (0, None)
            },
            Some('+') => {
                self.bump();
                (1, None)
            },
            Some('?') => {
                self.bump();
                (0, Some(1))
            },
            Some('{') => self.count()?,
            _ => return Ok(node),
        };
        let greedy = !self.eat('?');
        if let Some('*' | '+' | '?' | '{') = self.peek() {
            // `a**`: Rust's regex refuses it, and so does this.
            return Err(Error::new(self.at(), Kind::NothingToRepeat));
        }
        if let Some(m) = max {
            if m < min {
                return Err(Error::new(at, Kind::BadCount));
            }
        }
        Ok(Node::Repeat(Repeat { node: Box::new(node), min, max, greedy }))
    }

    /// A count, `{m}`, `{m,}` or `{m,n}`, from its `{` past its `}`: the
    /// least and the most.
    fn count(&mut self) -> Result<(u32, Option<u32>), Error> with {} {
        let at = self.at();
        self.bump();
        let min = self.number(at)?;
        let max = if self.eat(',') {
            if self.peek() == Some('}') { None } else { Some(self.number(at)?) }
        } else {
            Some(min)
        };
        if !self.eat('}') {
            return Err(Error::new(at, Kind::BadCount));
        }
        Ok((min, max))
    }

    /// A number of a count: digits, at most `MOST`.
    fn number(&mut self, at: usize) -> Result<u32, Error> with {} {
        let mut n: u32 = 0;
        let mut any = false;
        while let Some(c) = self.peek() {
            let Some(d) = digit(c) else { break };
            if d >= 10 {
                break;
            }
            self.bump();
            any = true;
            if n > MOST {
                continue;
            }
            n = n * 10 + d;
        }
        if !any {
            return Err(Error::new(at, Kind::BadCount));
        }
        if n > MOST {
            return Err(Error::new(at, Kind::CountTooBig));
        }
        Ok(n)
    }

    /// One thing: a char, a class, `.`, `^`, `$`, an escape or a group.
    fn atom(&mut self, depth: u32) -> Result<Node, Error> with alloc {
        let at = self.at();
        let Some(c) = self.peek() else { return Ok(Node::Empty) };
        self.bump();
        match c {
            '(' => self.group(at, depth),
            '[' => Ok(Node::Class(self.class(at)?)),
            '.' => Ok(Node::Class(Class::dot())),
            '^' => Ok(Node::Look(Look::Start)),
            '$' => Ok(Node::Look(Look::End)),
            '*' | '+' | '?' | '{' => Err(Error::new(at, Kind::NothingToRepeat)),
            '\\' => match self.escape(at, false)? {
                Escaped::Char(c) => Ok(Node::Class(self.literal(c))),
                Escaped::Class(k) => Ok(Node::Class(k)),
                Escaped::Look(l) => Ok(Node::Look(l)),
            },
            _ => Ok(Node::Class(self.literal(c))),
        }
    }

    /// The char `c`, in either case if letters are.
    fn literal(&self, c: char) -> Class with alloc {
        let mut k = Class::one(c);
        if self.ignore_case {
            k.fold();
        }
        k
    }

    /// A group, after its `(`, which is at `at`: `(..)`, `(?:..)`, `(?i:..)`
    /// or just flags, `(?i)`, which say what letters do until the group
    /// it's in ends.
    fn group(&mut self, at: usize, depth: u32) -> Result<Node, Error> with alloc {
        if depth >= DEEPEST {
            return Err(Error::new(at, Kind::TooDeep));
        }
        let outer = self.ignore_case;
        if self.eat('?') {
            let mut on = true;
            loop {
                let fat = self.at();
                match self.peek() {
                    Some('i') => self.ignore_case = on,
                    Some('-') if on => on = false,
                    Some(':') => {
                        self.bump();
                        break;
                    },
                    Some(')') => {
                        // Flags alone: they stay until this group's end.
                        self.bump();
                        return Ok(Node::Empty);
                    },
                    Some(_) => return Err(Error::new(fat, Kind::BadFlag)),
                    None => return Err(Error::new(at, Kind::UnclosedGroup)),
                }
                self.bump();
            }
        }
        let node = self.alt(depth + 1)?;
        if !self.eat(')') {
            return Err(Error::new(at, Kind::UnclosedGroup));
        }
        self.ignore_case = outer;
        Ok(node)
    }

    /// A class, after its `[`, which is at `at`: chars, ranges `a-z`,
    /// escapes and POSIX's classes `[:alpha:]`, all of them, or `[^..]`,
    /// none of them. A `]` first is one of its chars, and so is a `-` first
    /// or last.
    fn class(&mut self, at: usize) -> Result<Class, Error> with alloc {
        let negated = self.eat('^');
        let mut k = Class::empty();
        let mut first = true;
        loop {
            let iat = self.at();
            let Some(c) = self.peek() else { return Err(Error::new(at, Kind::UnclosedClass)) };
            if c == ']' && !first {
                self.bump();
                break;
            }
            first = false;
            self.bump();
            let lo = match c {
                '[' => {
                    if !self.eat(':') {
                        // Rust's regex nests classes, `[a[b]]`; this
                        // doesn't, and asks for `\[`.
                        return Err(Error::new(iat, Kind::BadClass));
                    }
                    let p = self.posix(iat)?;
                    k.union(&p);
                    continue;
                },
                '\\' => match self.escape(iat, true)? {
                    Escaped::Char(c) => c,
                    Escaped::Class(e) => {
                        k.union(&e);
                        continue;
                    },
                    Escaped::Look(_) => return Err(Error::new(iat, Kind::BadEscape)),
                },
                c => c,
            };
            // A range, unless the `-` is last.
            if self.peek() == Some('-') && self.peek2().is_some() && self.peek2() != Some(']') {
                self.bump();
                let hat = self.at();
                let Some(h) = self.peek() else { return Err(Error::new(at, Kind::UnclosedClass)) };
                self.bump();
                let hi = if h == '\\' {
                    match self.escape(hat, true)? {
                        Escaped::Char(c) => c,
                        _ => return Err(Error::new(hat, Kind::BadRange)),
                    }
                } else if h == '[' {
                    return Err(Error::new(hat, Kind::BadRange));
                } else {
                    h
                };
                if hi < lo {
                    return Err(Error::new(iat, Kind::BadRange));
                }
                k.add(lo, hi);
            } else {
                k.add(lo, lo);
            }
        }
        k.canon();
        if self.ignore_case {
            k.fold();
        }
        if negated {
            k.negate();
        }
        Ok(k)
    }

    /// One of POSIX's classes, `[:alpha:]`, after its `[:`, which is at
    /// `at`, past its `:]`; `[:^alpha:]` is the chars that aren't.
    fn posix(&mut self, at: usize) -> Result<Class, Error> with alloc {
        let negated = self.eat('^');
        let mut name: List<char> = List::new();
        loop {
            let Some(c) = self.peek() else { return Err(Error::new(at, Kind::BadClass)) };
            self.bump();
            if c == ':' {
                break;
            }
            name.push(c);
        }
        if !self.eat(']') {
            return Err(Error::new(at, Kind::BadClass));
        }
        let mut k = Class::empty();
        let s = name.as_slice();
        if s == ['a', 'l', 'n', 'u', 'm'].as_slice() {
            k.add('0', '9');
            k.add('A', 'Z');
            k.add('a', 'z');
        } else if s == ['a', 'l', 'p', 'h', 'a'].as_slice() {
            k.add('A', 'Z');
            k.add('a', 'z');
        } else if s == ['a', 's', 'c', 'i', 'i'].as_slice() {
            k.add('\0', '\x7F');
        } else if s == ['b', 'l', 'a', 'n', 'k'].as_slice() {
            k.add('\t', '\t');
            k.add(' ', ' ');
        } else if s == ['c', 'n', 't', 'r', 'l'].as_slice() {
            k.add('\0', '\x1F');
            k.add('\x7F', '\x7F');
        } else if s == ['d', 'i', 'g', 'i', 't'].as_slice() {
            k.add('0', '9');
        } else if s == ['g', 'r', 'a', 'p', 'h'].as_slice() {
            k.add('!', '~');
        } else if s == ['l', 'o', 'w', 'e', 'r'].as_slice() {
            k.add('a', 'z');
        } else if s == ['p', 'r', 'i', 'n', 't'].as_slice() {
            k.add(' ', '~');
        } else if s == ['p', 'u', 'n', 'c', 't'].as_slice() {
            k.add('!', '/');
            k.add(':', '@');
            k.add('[', '`');
            k.add('{', '~');
        } else if s == ['s', 'p', 'a', 'c', 'e'].as_slice() {
            k.add('\t', '\r');
            k.add(' ', ' ');
        } else if s == ['u', 'p', 'p', 'e', 'r'].as_slice() {
            k.add('A', 'Z');
        } else if s == ['w', 'o', 'r', 'd'].as_slice() {
            k = word();
        } else if s == ['x', 'd', 'i', 'g', 'i', 't'].as_slice() {
            k.add('0', '9');
            k.add('A', 'F');
            k.add('a', 'f');
        } else {
            return Err(Error::new(at, Kind::BadClass));
        }
        k.canon();
        if negated {
            k.negate();
        }
        Ok(k)
    }

    /// What follows a `\`, which is at `at`: a char, a class or a place.
    /// `\b` and `\B` aren't places in a class.
    fn escape(&mut self, at: usize, in_class: bool) -> Result<Escaped, Error> with alloc {
        let Some(c) = self.peek() else { return Err(Error::new(at, Kind::BadEscape)) };
        self.bump();
        let mut k = Class::empty();
        let negated = match c {
            'd' | 's' | 'w' => false,
            'D' | 'S' | 'W' => true,
            'b' if !in_class => return Ok(Escaped::Look(Look::Word)),
            'B' if !in_class => return Ok(Escaped::Look(Look::NotWord)),
            'n' => return Ok(Escaped::Char('\n')),
            't' => return Ok(Escaped::Char('\t')),
            'r' => return Ok(Escaped::Char('\r')),
            'f' => return Ok(Escaped::Char('\x0C')),
            'v' => return Ok(Escaped::Char('\x0B')),
            'a' => return Ok(Escaped::Char('\x07')),
            'x' => return Ok(Escaped::Char(self.hex(at, 2)?)),
            'u' => return Ok(Escaped::Char(self.hex(at, 4)?)),
            // Any other ASCII but a letter or digit stands for itself, so
            // `\.`, `\-` and `\\` do, and what will mean something later
            // can't be one now.
            c if c as u32 > 0x20
                && c as u32 < 0x7F
                && !c.is_ascii_alphabetic()
                && !c.is_ascii_digit() => return Ok(Escaped::Char(c)),
            _ => return Err(Error::new(at, Kind::BadEscape)),
        };
        match c {
            'd' | 'D' => k.add('0', '9'),
            's' | 'S' => {
                k.add('\t', '\r');
                k.add(' ', ' ');
            },
            _ => k = word(),
        }
        k.canon();
        if negated {
            k.negate();
        }
        Ok(Escaped::Class(k))
    }

    /// A char by its value in hexadecimal, after `\x` or `\u`: `digits`
    /// digits, or any number in braces, `\x{1F600}`. The `\` is at `at`.
    fn hex(&mut self, at: usize, digits: u32) -> Result<char, Error> with {} {
        let braced = self.eat('{');
        let mut n: u32 = 0;
        let mut count: u32 = 0;
        loop {
            if braced && self.eat('}') {
                break;
            }
            if !braced && count == digits {
                break;
            }
            let Some(c) = self.peek() else { return Err(Error::new(at, Kind::BadEscape)) };
            let Some(d) = digit(c) else { return Err(Error::new(at, Kind::BadEscape)) };
            self.bump();
            if n > MAX || count >= 8 {
                return Err(Error::new(at, Kind::BadEscape));
            }
            n = n * 16 + d;
            count = count + 1;
        }
        if count == 0 {
            return Err(Error::new(at, Kind::BadEscape));
        }
        match char::from_u32(n) {
            Some(c) => Ok(c),
            None => Err(Error::new(at, Kind::BadEscape)),
        }
    }
}

/// What an escape stands for.
#[derive(Discard)]
enum Escaped { Char(char), Class(Class), Look(Look) }

/// What the hexadecimal digit `c` is worth, if it's one.
fn digit(c: char) -> Option<{ d: u32 | d < 16 }> with {} {
    match c {
        '0'..='9' => Some(c as u32 - 0x30),
        'a'..='f' => Some(c as u32 - 0x57),
        'A'..='F' => Some(c as u32 - 0x37),
        _ => None,
    }
}

/// The bytes of words, `\w`: ASCII's letters and digits, and `_`.
fn word() -> Class with alloc {
    let mut k = Class::empty();
    k.add('0', '9');
    k.add('A', 'Z');
    k.add('_', '_');
    k.add('a', 'z');
    k
}
